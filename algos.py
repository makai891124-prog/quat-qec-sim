"""E2: quantum-advantage-type algorithms on the quaternion float-only engine (no noise injected)."""
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qsv import QuatSV, RefSV, axis_angle_quat  # noqa: E402

OUT = os.path.join(HERE, "results")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def prob_of(q: QuatSV, index: int) -> float:
    bits = tuple((index >> (q.n - 1 - k)) & 1 for k in range(q.n))
    s = q.state[bits].to(torch.float64)
    return float(s[0] ** 2 + s[1] ** 2)


def hall(q: QuatSV, qubits=None):
    for k in (range(q.n) if qubits is None else qubits):
        q.h(k)


# ----------------------------------------------------------------------------- Grover
def grover(n: int, dtype="fp64", rounds_factor=1.0, marked=None, gate_bits=None, record_every=1):
    N = 2 ** n
    marked = (0b1011 * 37 + 5) % N if marked is None else marked
    q = QuatSV(n, dtype, gate_bits=gate_bits, renorm_gate=gate_bits is not None)
    dev = q.device
    sign = torch.ones(N, dtype=torch.float64, device=dev)
    sign[marked] = -1.0
    zero = torch.ones(N, dtype=torch.float64, device=dev)
    zero[0] = -1.0
    hall(q)
    theta = math.asin(1 / math.sqrt(N))
    k_opt = int(math.floor(math.pi / (4 * theta)))
    K = int(rounds_factor * k_opt)
    ps = [prob_of(q, marked)]
    ks = [0]
    t0 = time.perf_counter()
    for it in range(1, K + 1):
        q.phase_oracle(sign)
        hall(q)
        q.phase_oracle(zero)
        hall(q)
        if it % record_every == 0 or it == K:
            ps.append(prob_of(q, marked))
            ks.append(it)
    sync()
    wall = time.perf_counter() - t0
    th = [math.sin((2 * k + 1) * theta) ** 2 for k in ks]
    err = [abs(a - b) for a, b in zip(ps, th)]
    return {"n": n, "dtype": dtype, "gate_bits": gate_bits, "iterations": K, "k_opt": k_opt,
            "P_final": ps[-1], "P_theory_final": th[-1], "max_abs_err": max(err), "final_abs_err": err[-1],
            "norm2": q.norm2(), "wall_s": wall, "gates": q.gate_count, "ks": ks[:: max(1, len(ks) // 200)],
            "p_sim": ps[:: max(1, len(ks) // 200)], "p_th": th[:: max(1, len(ks) // 200)]}


# ----------------------------------------------------------------------------- DJ / BV
def deutsch_jozsa(n: int, kind: str, seed=0):
    rng = np.random.default_rng(seed)
    N = 2 ** n
    q = QuatSV(n)
    hall(q)
    if kind == "constant_1":
        sign = -torch.ones(N, dtype=torch.float64, device=q.device)
    elif kind == "constant_0":
        sign = torch.ones(N, dtype=torch.float64, device=q.device)
    else:
        f = np.zeros(N, dtype=np.int8)
        f[rng.permutation(N)[: N // 2]] = 1
        sign = torch.from_numpy(1.0 - 2.0 * f).to(q.device)
    q.phase_oracle(sign)
    hall(q)
    return {"n": n, "kind": kind, "P_all_zero": prob_of(q, 0)}


def bernstein_vazirani(n: int, seed=0):
    rng = np.random.default_rng(seed)
    s = int(rng.integers(0, 2 ** n))
    N = 2 ** n
    idx = torch.arange(N, dtype=torch.int64)
    par = torch.zeros(N, dtype=torch.int64)
    x = idx & s
    while True:  # parity of x & s
        par ^= (x & 1)
        x = x >> 1
        if int(x.max()) == 0:
            break
    q = QuatSV(n)
    hall(q)
    q.phase_oracle((1.0 - 2.0 * par.double()).to(q.device))
    hall(q)
    return {"n": n, "secret": s, "P_secret": prob_of(q, s)}


# ----------------------------------------------------------------------------- QFT / Shor
def qft(q: QuatSV, qubits):
    m = len(qubits)
    for i in range(m):
        q.h(qubits[i])
        for j in range(i + 1, m):
            q.cphase(qubits[j], qubits[i], math.pi / 2 ** (j - i))
    for i in range(m // 2):
        q.swap(qubits[i], qubits[m - 1 - i])


def qft_check(n: int, seed=5):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi /= np.linalg.norm(psi)
    q = QuatSV(n)
    q.set_amplitudes(psi)
    qft(q, list(range(n)))
    ref = np.fft.ifft(psi) * math.sqrt(2 ** n)  # |x> -> sum_k e^{+2 pi i xk/N}|k>/sqrt N
    return {"n": n, "max_err_vs_numpy_fft": float(np.max(np.abs(q.amplitudes() - ref)))}


def cf_period_candidates(k: int, Q: int, N: int):
    fr = Fraction(k, Q).limit_denominator(N - 1)
    return fr.denominator


def shor_period(N: int, a: int):
    n = N.bit_length()
    t = 2 * n
    Q = 2 ** t
    total = t + n
    r_true = next(r for r in range(1, N) if pow(a, r, N) == 1)
    q = QuatSV(total)
    hall(q, range(t))
    # exact XOR oracle |x>|y> -> |x>|y xor a^x mod N> as one basis permutation (integer arithmetic only)
    xs = torch.arange(Q, dtype=torch.int64)
    fx = torch.tensor([pow(a, int(x), N) for x in range(Q)], dtype=torch.int64) if Q <= 2 ** 18 else None
    if fx is None:
        per = np.empty(Q, dtype=np.int64)
        cur = 1
        for x in range(Q):
            per[x] = cur
            cur = (cur * a) % N
        fx = torch.from_numpy(per)
    ys = torch.arange(2 ** n, dtype=torch.int64)
    old = (xs[:, None] << n) | ys[None, :]
    new = (xs[:, None] << n) | (ys[None, :] ^ fx[:, None])
    perm = torch.empty(2 ** total, dtype=torch.int64)
    perm[old.reshape(-1)] = new.reshape(-1)
    q.permute_basis(perm.to(q.device))
    qft(q, list(range(t)))
    P = q.marginal(list(range(t))).reshape(-1).cpu().numpy()
    # independent complex128 reference for the counting-register distribution
    fxn = fx.numpy()
    Pref = np.zeros(Q)
    for y in np.unique(fxn):
        ind = (fxn == y).astype(np.complex128)
        Pref += np.abs(np.fft.fft(ind)) ** 2 / (Q * Q)
    tv = 0.5 * float(np.abs(P - Pref).sum())
    # period extraction by continued fractions, summed over the exact outcome distribution
    # a measured k succeeds if the continued-fraction denominator d (or a small multiple of it) equals the true order
    top = np.argsort(P)[::-1][: 4 * r_true]
    factor_ok = r_true % 2 == 0 and pow(a, r_true // 2, N) != N - 1 and 1 < math.gcd(pow(a, r_true // 2, N) - 1, N) < N

    def recovers(k):
        d = cf_period_candidates(k, Q, N)
        return any(d * mult == r_true for mult in range(1, 7))

    good = np.array([recovers(k) if (P[k] > 1e-12 or Pref[k] > 1e-12) else False for k in range(Q)])
    p_period = float(P[good].sum())
    p_period_ref = float(Pref[good].sum())
    p_factor = p_period if factor_ok else 0.0
    return {"N": N, "a": a, "order_true": r_true, "qubits": total, "norm2": q.norm2(), "tv_distance_vs_fft_reference": tv,
            "P_period_recovered": p_period, "P_period_recovered_theory": p_period_ref,
            "P_factor": p_factor, "peak_outcomes": [int(k) for k in top[:min(r_true, 8)]],
            "peak_prob_sum": float(P[top[:r_true]].sum()), "gates": q.gate_count}


# ----------------------------------------------------------------------------- GHZ
def ghz(n: int):
    q = QuatSV(n)
    q.h(0)
    for k in range(n - 1):
        q.cx(k, k + 1)
    psi_p = prob_of(q, 0) + prob_of(q, 2 ** n - 1)
    fid = psi_p  # both extreme amplitudes are 1/sqrt2 with zero relative phase (checked below)
    a0 = q.state[(0,) * n].to(torch.float64)
    a1 = q.state[(1,) * n].to(torch.float64)
    rel_phase = math.atan2(float(a1[1] * a0[0] - a1[0] * a0[1]), float(a1[0] * a0[0] + a1[1] * a0[1]))
    # parity oscillation (phase super-resolution): Rz(phi) on every qubit then H on all
    out = []
    for phi in np.linspace(0, 2 * math.pi / n, 9):
        c = q.clone()
        for k in range(n):
            c.rz(k, float(phi))
        hall(c)
        s = c.probabilities().reshape(-1)
        idx = torch.arange(2 ** n, device=s.device)
        par = torch.zeros_like(idx)
        x = idx.clone()
        for _ in range(n):
            par ^= (x & 1)
            x >>= 1
        e = float(((1 - 2 * par.double()) * s).sum())
        out.append((float(phi), e, math.cos(n * float(phi))))
    err = max(abs(e - th) for _, e, th in out)
    return {"n": n, "ghz_population": fid, "rel_phase": rel_phase, "parity_max_err_vs_cos_n_phi": err}


# ----------------------------------------------------------------------------- RCS / XEB
def grid_edges(rows, cols):
    pats = {0: [], 1: [], 2: [], 3: []}
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                pats[(c % 2)].append((i, i + 1))
            if r + 1 < rows:
                pats[2 + (r % 2)].append((i, i + cols))
    return pats


SQRT_GATES = [(axis_angle_quat((1, 0, 0), math.pi / 2)), (axis_angle_quat((0, 1, 0), math.pi / 2)),
              (axis_angle_quat((1, 1, 0), math.pi / 2))]


def rcs_circuit(rows, cols, depth, seed):
    rng = np.random.default_rng(seed)
    n = rows * cols
    pats = grid_edges(rows, cols)
    order = [0, 2, 1, 3]
    layers = []
    last = [-1] * n
    for d in range(depth):
        sq = []
        for k in range(n):
            g = int(rng.integers(3))
            while g == last[k]:
                g = int(rng.integers(3))
            last[k] = g
            sq.append(g)
        layers.append((sq, pats[order[d % 4]]))
    return n, layers


def run_rcs_layers(q: QuatSV, layers, upto=None, hook=None):
    for d, (sq, edges) in enumerate(layers):
        if upto is not None and d >= upto:
            break
        for k, g in enumerate(sq):
            q.apply(k, SQRT_GATES[g], 0.0)
        for a, b in edges:
            q.cz(a, b)
        if hook:
            hook(d + 1, q)


def rcs_xeb(rows=4, cols=5, depth=20, seed=1, configs=None):
    n, layers = rcs_circuit(rows, cols, depth, seed)
    configs = configs or [("fp64", None), ("fp32", None), ("fp16", None), ("bf16", None),
                          ("fp64", 12), ("fp64", 8), ("fp64", 6), ("fp64", 4)]
    ideal = QuatSV(n)
    ideal_p = {}
    run_rcs_layers(ideal, layers, hook=lambda d, s: ideal_p.__setitem__(d, s.probabilities().clone()))
    N = 2 ** n
    res = []
    for dt, gb in configs:
        q = QuatSV(n, dt, gate_bits=gb, renorm_gate=gb is not None)
        series = []

        def hook(d, s, series=series):
            p = s.probabilities()
            p = p / p.sum()
            pi = ideal_p[d]
            xeb = N * float((p * pi).sum()) - 1.0
            self_xeb = N * float((pi * pi).sum()) - 1.0
            series.append((d, xeb / self_xeb, self_xeb, 0.5 * float((p - pi).abs().sum())))

        run_rcs_layers(q, layers, hook=hook)
        res.append({"dtype": dt, "gate_bits": gb, "F_xeb": [s[1] for s in series], "self_xeb": [s[2] for s in series],
                    "tv": [s[3] for s in series]})
        print(f"  RCS {dt} gb={gb}: F_xeb(d={depth})={series[-1][1]:.6f}  TV={series[-1][3]:.2e}")
    return {"n": n, "depth": depth, "gates_per_cycle": n + len(layers[0][1]), "configs": res}


# ----------------------------------------------------------------------------- OTOC / echo
def floquet_layer_ops(n, theta_zz, hx, hz, seed=0):
    """One kicked-Ising Floquet period U = exp(-i sum h_k) exp(-i J sum ZZ), with generic (non-Clifford) angles."""
    rng = np.random.default_rng(seed)
    return [(hx + 0.05 * float(rng.normal()), hz + 0.05 * float(rng.normal())) for _ in range(n)]


def apply_floquet(q: QuatSV, fields, theta_zz, inverse=False):
    n = q.n
    sgn = -1.0 if inverse else 1.0
    if not inverse:
        for k in range(n - 1):
            q.cx(k, k + 1); q.rz(k + 1, theta_zz); q.cx(k, k + 1)
        for k in range(n):
            q.rx(k, fields[k][0]); q.rz(k, fields[k][1])
    else:
        for k in reversed(range(n)):
            q.rz(k, -fields[k][1]); q.rx(k, -fields[k][0])
        for k in reversed(range(n - 1)):
            q.cx(k, k + 1); q.rz(k + 1, -theta_zz); q.cx(k, k + 1)


def echo_and_otoc(n=16, T=12, dtype="fp64", gate_bits=None, b=0, m=None, seed=3):
    m = n - 1 if m is None else m
    fields = floquet_layer_ops(n, theta_zz=0.9, hx=0.8, hz=0.6, seed=seed)
    rows = []
    for t in range(0, T + 1):
        q = QuatSV(n, dtype, gate_bits=gate_bits, renorm_gate=gate_bits is not None)
        for k in range(n):
            q.ry(k, 0.4 + 0.1 * k)  # generic product start state
        ref = q.amplitudes().copy()
        for _ in range(t):
            apply_floquet(q, fields, 0.9)
        # time reversal without butterfly -> Loschmidt echo
        e = q.clone()
        for _ in range(t):
            apply_floquet(e, fields, 0.9, inverse=True)
        echo = abs(np.vdot(ref, e.amplitudes())) ** 2 / e.norm2()
        # butterfly X_b, then reverse, then measure Z_m on W|psi>
        q.x(b)
        for _ in range(t):
            apply_floquet(q, fields, 0.9, inverse=True)
        # OTOC = <psi| W Z_m W |psi>; with Heisenberg W = U^-t X_b U^t  -> value = <phi|Z_m|phi>
        otoc = q.expect_pauli("I" * m + "Z" + "I" * (n - m - 1)) / q.norm2()
        rows.append({"t": t, "echo": float(echo), "otoc": float(otoc)})
    return {"n": n, "dtype": dtype, "gate_bits": gate_bits, "rows": rows}


def main(sections=None):
    path = os.path.join(OUT, "e2_algos.json")
    res = json.load(open(path)) if (sections and os.path.exists(path)) else {}
    want = lambda s: (not sections) or s in sections
    t0 = time.time()
    if want("grover"):
        run_grover(res)
    if want("dj"):
        run_dj(res)
    if want("shor"):
        run_shor(res)
    if want("ghz"):
        run_ghz(res)
    if want("rcs"):
        print("== RCS / XEB (4x5 grid, 20 cycles)")
        res["rcs"] = rcs_xeb(configs=[("fp64", None), ("fp32", None), ("fp16", None), ("bf16", None), ("fp64", 12),
                                      ("fp64", 8), ("fp64", 6), ("fp64", 4), ("fp64", 3), ("fp64", 2), ("fp64", 1)])
    if want("otoc"):
        print("== Echo / OTOC")
        res["otoc"] = []
        for dt, gb in [("fp64", None), ("fp32", None), ("fp16", None), ("bf16", None)]:
            r = echo_and_otoc(n=16, T=12, dtype=dt, gate_bits=gb, b=4, m=8)
            print(f"  {dt}: echo(T=12)={r['rows'][-1]['echo']:.8f} otoc(T=12)={r['rows'][-1]['otoc']:.6f}")
            res["otoc"].append(r)
        res["otoc_n22"] = echo_and_otoc(n=22, T=12, b=8, m=11)
        print("  n=22 fp64:", [(x['t'], round(x['otoc'], 4)) for x in res['otoc_n22']['rows']])
    res["wall_total_s"] = res.get("wall_total_s", 0) + time.time() - t0
    with open(path, "w") as f:
        json.dump(res, f)
    print("done", res["wall_total_s"], "s")


def run_grover(res):
    print("== Grover")
    res["grover"] = []
    for n in [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]:
        r = grover(n, record_every=1 if n <= 18 else 4)
        print(f"  n={n}: k={r['iterations']} P={r['P_final']:.12f} theory={r['P_theory_final']:.12f} max_err={r['max_abs_err']:.2e} wall={r['wall_s']:.1f}s")
        res["grover"].append(r)
    print("== Grover long (3x optimal rounds, n=14) fp64/fp32/fp16/bf16")
    res["grover_long"] = []
    for dt in ["fp64", "fp32", "fp16", "bf16"]:
        r = grover(14, dtype=dt, rounds_factor=3.0)
        print(f"  {dt}: max_err={r['max_abs_err']:.2e} norm2={r['norm2']:.6f}")
        res["grover_long"].append(r)


def run_dj(res):
    print("== DJ / BV")
    res["dj"] = [deutsch_jozsa(n, k) for n in [8, 16, 22] for k in ["constant_0", "constant_1", "balanced"]]
    for r in res["dj"]:
        print("  ", r)
    res["bv"] = [bernstein_vazirani(n, seed=n) for n in [8, 16, 22]]
    for r in res["bv"]:
        print("  ", r)
    print("== QFT")
    res["qft"] = [qft_check(n) for n in [6, 10, 14, 18, 20]]
    for r in res["qft"]:
        print("  ", r)


def run_shor(res):
    print("== Shor")
    res["shor"] = []
    for N, a in [(15, 7), (21, 2), (35, 2), (55, 2), (77, 2), (91, 2), (143, 2)]:
        r = shor_period(N, a)
        print(f"  N={N} a={a} r={r['order_true']} qubits={r['qubits']} TV={r['tv_distance_vs_fft_reference']:.2e} P_period={r['P_period_recovered']:.4f} (theory {r['P_period_recovered_theory']:.4f}) P_factor={r['P_factor']:.4f}")
        res["shor"].append(r)


def run_ghz(res):
    print("== GHZ")
    res["ghz"] = [ghz(n) for n in [8, 16, 24]]
    for r in res["ghz"]:
        print("  ", r)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
