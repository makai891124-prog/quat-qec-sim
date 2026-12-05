"""E4: circuit-level surface-17 checks, long-time logical dynamics, arithmetic-precision-only stress runs.

Error sources (no injected randomness / noise anywhere):
  * deterministic coherent float-rounding residual of quaternion gates, E_k = round_m(Q_k) Q_k^-1, applied L-fold per cycle;
  * arithmetic precision of the engine itself (fp32/fp16/bf16 storage rounding) in the 'precision' section.
Sections: circuit | static | varying | engine_long | precision   (python exp_qec2.py [section ...])
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qsv import QuatSV  # noqa: E402
from qec import (surface3, repetition, build_decoder, BLOCH_INPUTS, SURF3_X, SURF3_Z, bloch_from_rho)  # noqa: E402
from qec_fast import (FastCode, error_quats, qpow_vec, apply_pauli_vec, affine_compose)  # noqa: E402

OUT = os.path.join(HERE, "results", "e4_longrun.json")
M_BITS = 5
NQ = 9
CODE = surface3()
STABS = CODE.stabs  # 4 Z-type then 4 X-type
LX, LZ, LY = "XIIXIIXII", "ZZZIIIIII", "YZZXIIXII"


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(res):
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=float)


def static_errs(L, n=NQ, off=1, xonly=False):
    E = error_quats(np.arange(off, off + n), M_BITS)
    if xonly:
        a = np.arcsin(np.clip(E[:, 1], -1, 1)) * L
        return np.stack([np.cos(a), np.sin(a), 0 * a, 0 * a], axis=-1)
    return qpow_vec(E, L)


def seq_errs(t0, B, L, n=NQ, off=1, xonly=False):
    """Errors of cycles t0..t0+B-1: qubit j of cycle t uses gate index off + t*NQ + j (low-discrepancy, deterministic)."""
    idx = off + (t0 + np.arange(B))[:, None] * NQ + np.arange(n)[None, :]
    E = error_quats(idx, M_BITS)
    if xonly:
        a = np.arcsin(np.clip(E[..., 1], -1, 1)) * L
        return np.stack([np.cos(a), np.sin(a), 0 * a, 0 * a], axis=-1)
    return qpow_vec(E, L)


def p_of(errs):
    return float(np.mean(errs[..., 1] ** 2 + errs[..., 2] ** 2 + errs[..., 3] ** 2))


def rot_of(E):
    """Bloch rotation matrices (..., 3, 3) of unit quaternions."""
    w, x, y, z = [E[..., i] for i in range(4)]
    R = np.empty(E.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - w * z); R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y); R[..., 2, 1] = 2 * (y * z + w * x); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def eps_from(m, T):
    """Hardware-style logical error per cycle from a memory decay  <O>(T) = (1-2 eps)^T."""
    return float(0.5 * (1 - m ** (1.0 / T))) if m > 0 else float("nan")


def polar_angle(M):
    u, s, vt = np.linalg.svd(M)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return float(math.acos(max(-1, min(1, (np.trace(R) - 1) / 2)))), s


# ------------------------------------------------------------------------------------------ circuit-level pieces
def extraction_circuit(q: QuatSV):
    for i, sup in enumerate(SURF3_Z):  # Z-type: CNOT data -> ancilla
        for d in sup:
            q.cx(d, 9 + i)
    for i, sup in enumerate(SURF3_X):  # X-type: H, CNOT ancilla -> data, H
        a = 13 + i
        q.h(a)
        for d in sup:
            q.cx(a, d)
        q.h(a)


def circuit_ptm(FC, DEC, errs):
    c0, c1 = FC.cw[:, 0], FC.cw[:, 1]
    out = {}
    leak = 0.0
    for name, (a, b) in BLOCH_INPUTS.items():
        psi = np.zeros((512, 256), dtype=np.complex128)
        psi[:, 0] = a * c0 + b * c1
        q = QuatSV(17, "fp64", "cpu")
        q.set_amplitudes(psi.reshape(-1))
        for k in range(9):
            q.apply(k, tuple(errs[k]), 0.0)
        extraction_circuit(q)
        A = q.amplitudes().reshape(512, 256)
        rho = np.zeros((2, 2), dtype=np.complex128)
        for j in range(256):
            col = A[:, j]
            if np.vdot(col, col).real < 1e-30:
                continue
            bits = tuple((j >> (7 - i)) & 1 for i in range(8))
            v = apply_pauli_vec(col, DEC(bits), 9)
            amp = np.array([np.vdot(c0, v), np.vdot(c1, v)])
            rho += np.outer(amp, amp.conj())
            leak += (np.vdot(v, v).real - np.vdot(amp, amp).real) / 6
        out[name] = rho
    rv = {k: bloch_from_rho(v) for k, v in out.items()}
    M = np.zeros((3, 3))
    for j, ax in enumerate("xyz"):
        M[:, j] = 0.5 * (rv["+" + ax] - rv["-" + ax])
    return M, np.mean([v for v in rv.values()], axis=0), float(leak)


def init_data(FC, bloch=(1, 1, 1)):
    b = np.array(bloch, float)
    b /= np.linalg.norm(b)
    th, ph = math.acos(b[2]), math.atan2(b[1], b[0])
    a, bb = math.cos(th / 2), math.sin(th / 2) * np.exp(1j * ph)
    return a * FC.cw[:, 0] + bb * FC.cw[:, 1], b


def bloch_of(q: QuatSV):
    pad = "I" * (q.n - 9)
    return np.array([q.expect_pauli(LX + pad), q.expect_pauli(LY + pad), q.expect_pauli(LZ + pad)])


def cycle_data_only(q: QuatSV, errs, dec, correct=True, project=True):
    """One QEC cycle on the 9 data qubits: coherent error layer, sequential argmax stabiliser measurement, lookup correction."""
    for k in range(9):
        q.apply(k, tuple(errs[k]), 0.0)
    bits, pb = [], 1.0
    if project:
        for s in STABS:
            e = q.expect_pauli(s)
            sgn = 1 if e >= 0 else -1
            p = q.project_pauli(s, sgn, renorm=True)
            bits.append(0 if sgn == 1 else 1)
            pb *= p
        if correct and any(bits):
            q.apply_pauli(dec(tuple(bits)))
    return tuple(bits), pb


# ------------------------------------------------------------------------------------------ sections
def sec_circuit(res):
    FC = FastCode(CODE)
    DEC = build_decoder(CODE)
    t0 = time.time()
    rows = []
    for L in (4, 16, 32):
        errs = static_errs(L)
        M, t, leak = circuit_ptm(FC, DEC, errs)
        P = FC.ptm(errs[None])[0]
        rows.append({"L": L, "p_phys": p_of(errs), "max_dM": float(np.abs(M - P[1:, 1:]).max()),
                     "max_dt": float(np.abs(t - P[1:, 0]).max()), "leak": leak, "p_L": float((3 - np.trace(M)) / 4)})
        print("circuit-level one-cycle PTM (17 qubits, 256 ancilla outcomes) vs dense code-capacity:", rows[-1], flush=True)
    # multi-cycle trajectory with ancilla qubits (measure_argmax + reset) vs data-only trajectory
    errs = static_errs(8)
    psi0, b0 = init_data(FC)
    full = np.zeros((512, 256), dtype=np.complex128)
    full[:, 0] = psi0
    q17 = QuatSV(17, "fp64", "cpu")
    q17.set_amplitudes(full.reshape(-1))
    q9 = QuatSV(9, "fp64", "cpu")
    q9.set_amplitudes(psi0)
    T = 100
    tr = []
    for t in range(1, T + 1):
        for k in range(9):
            q17.apply(k, tuple(errs[k]), 0.0)
        extraction_circuit(q17)
        bits = []
        for i in range(8):
            o, _ = q17.reset_zero(9 + i)
            bits.append(o)
        if any(bits):
            q17.apply_pauli(DEC(tuple(bits)) + "I" * 8)
        cycle_data_only(q9, errs, DEC)
        if t % 10 == 0:
            tr.append({"t": t, "dBloch": float(np.abs(bloch_of(q17) - bloch_of(q9)).max()), "syn17": sum(bits),
                       "bloch17": bloch_of(q17).tolist(), "bloch9": bloch_of(q9).tolist()})
    res["circuit_vs_codecap"] = {"one_cycle": rows, "trajectory_T": T, "L": 8, "trace": tr,
                                 "max_dBloch": max(r["dBloch"] for r in tr), "sec": time.time() - t0}
    print("trajectory 17q vs 9q max |dBloch| =", res["circuit_vs_codecap"]["max_dBloch"], flush=True)


def sec_static(res):
    """Static per-cycle error layer => constant logical channel P; exact P^T up to 1e9 cycles."""
    FC = FastCode(CODE)
    out = {}
    for L in (4, 8, 16, 32):
        errs = static_errs(L)
        P = FC.ptm(errs[None])[0]
        ang, sv = polar_angle(P[1:, 1:])
        bare_ang = np.array([2 * math.acos(min(1, e[0])) for e in errs])
        row = {"L": L, "p_phys": p_of(errs), "p_L": float((3 - np.trace(P[1:, 1:])) / 4), "phi_L": ang,
               "sv": sv.tolist(), "bare_angle_mean": float(bare_ang.mean()), "P": P.tolist()}
        Ts = [1, 10, 100, 1000, 10 ** 4, 10 ** 5]
        it = affine_compose(np.broadcast_to(P, (10 ** 5, 4, 4)), Ts)
        pw = []
        for T in Ts + [10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9]:
            R, base, n = np.eye(4), P.copy(), T
            while n:
                if n & 1:
                    R = base @ R
                base = base @ base
                n >>= 1
            pw.append(R)
        row["iter_vs_power_maxdiff"] = [float(np.abs(it[i] - pw[i]).max()) for i in range(len(Ts))]
        v0 = np.array([1, 1, 1]) / math.sqrt(3)
        row["Ts"] = Ts + [10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9]
        row["bloch_T"] = [(R[1:, 1:] @ v0 + R[1:, 0]).tolist() for R in pw]
        row["fid_T"] = [float(0.5 * (1 + (R[1:, 1:] @ v0 + R[1:, 0]) @ v0)) for R in pw]
        out[str(L)] = row
        print("static L=%d p_phys=%.2e p_L=%.2e phi_L=%.3e rad/cycle, bare mean angle %.3e; P^T vs iter %s" % (
            L, row["p_phys"], row["p_L"], ang, row["bare_angle_mean"], row["iter_vs_power_maxdiff"]), flush=True)
    res["static"] = out


def long_compose(FC, T, L, xonly, n, chunk=128, ts=None):
    ts = ts or sorted({int(round(10 ** (k / 4))) for k in range(0, int(4 * math.log10(T)) + 1)} | {T})
    cur = np.eye(4)
    want = set(ts)
    res = {}
    done = 0
    pph = []
    while done < T:
        B = min(chunk, T - done)
        errs = seq_errs(done, B, L, n=n, xonly=xonly)
        pph.append(p_of(errs))
        P = FC.ptm(errs)
        for b in range(B):
            cur = P[b] @ cur
            if (done + b + 1) in want:
                res[done + b + 1] = cur.copy()
        done += B
    return res, float(np.mean(pph))


def bare_compose(T, L, xonly, ts):
    """Unencoded qubits j=0..8 evolve under the same error sequences (rotation composed in SO(3))."""
    out = {j: {} for j in range(NQ)}
    cur = [np.eye(3) for _ in range(NQ)]
    want = set(ts)
    done, chunk = 0, 1024
    while done < T:
        B = min(chunk, T - done)
        R = rot_of(seq_errs(done, B, L, n=NQ, xonly=xonly))
        for b in range(B):
            for j in range(NQ):
                cur[j] = R[b, j] @ cur[j]
            if (done + b + 1) in want:
                for j in range(NQ):
                    out[j][done + b + 1] = cur[j].copy()
        done += B
    return out


def sec_varying(res):
    out = {"surface3": {}, "rep": {}}
    FC = FastCode(CODE)
    T = 100000
    for L in (8, 16, 32):
        t0 = time.time()
        comp, pph = long_compose(FC, T, L, False, 9)
        ts = sorted(comp)
        bare = bare_compose(T, L, False, ts)
        rows = []
        for t in ts:
            C = comp[t]
            M = C[1:, 1:]
            bz = np.mean([bare[j][t][2, 2] for j in range(NQ)])
            bx = np.mean([bare[j][t][0, 0] for j in range(NQ)])
            rows.append({"T": t, "p_L": float((3 - np.trace(M)) / 4), "Mzz": float(M[2, 2]), "Mxx": float(M[0, 0]),
                         "eps_Z": eps_from(M[2, 2], t), "eps_X": eps_from(M[0, 0], t),
                         "bare_Mzz": float(bz), "bare_eps_Z": eps_from(bz, t), "bare_Mxx": float(bx),
                         "bare_eps_X": eps_from(bx, t)})
        sel = [r for r in rows if 10 <= r["T"] <= 10000 and r["p_L"] < 0.05]
        expo = float(np.polyfit(np.log([r["T"] for r in sel]), np.log([r["p_L"] for r in sel]), 1)[0]) if len(sel) > 3 else None
        out["surface3"][str(L)] = {"p_phys": pph, "rows": rows, "exponent_pL_vs_T": expo, "sec": time.time() - t0}
        r = [x for x in rows if x["T"] == 1000]
        print(f"surface3 L={L} p_phys={pph:.3e} T=1000: eps_Z={r[0]['eps_Z']:.3e} bare={r[0]['bare_eps_Z']:.3e} "
              f"expo(T)={expo} ({time.time() - t0:.0f}s)", flush=True)
    T = 20000
    for L in (8, 16, 32):
        row = {}
        for d in (3, 5, 7, 9):
            t0 = time.time()
            FCd = FastCode(repetition(d))
            comp, pph = long_compose(FCd, T, L, True, d, ts=[1, 10, 100, 1000, 10000, 20000])
            row[str(d)] = {"p_phys": pph, "rows": [
                {"T": t, "p_L": float((3 - np.trace(C[1:, 1:])) / 4), "Mzz": float(C[3, 3]),
                 "eps_Z": eps_from(C[3, 3], t)} for t, C in sorted(comp.items())], "sec": time.time() - t0}
            e = row[str(d)]["rows"]
            print(f"rep d={d} L={L} p_phys={pph:.3e} eps_Z(T=1000)={e[3]['eps_Z']:.3e} eps_Z(T=1e4)={e[4]['eps_Z']:.3e} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        out["rep"][str(L)] = row
    res["varying"] = out


def sec_engine_long(res):
    """Engine (quaternion float statevector) vs exact Kraus: long argmax-branch runs with a static coherent error layer."""
    FC = FastCode(CODE)
    DEC = build_decoder(CODE)
    out = {}
    psi0, b0 = init_data(FC)
    for L in (8, 16):
        errs = static_errs(L)
        K0 = FC.kraus(errs[None])[0, 0]  # syndrome-0 Kraus operator
        a0 = np.array([np.vdot(FC.cw[:, 0], psi0), np.vdot(FC.cw[:, 1], psi0)])
        ref = {}
        v, logp = a0.copy(), 0.0
        Tm = 20000
        for t in range(1, Tm + 1):
            v = K0 @ v
            n2 = float(np.vdot(v, v).real)
            logp += math.log(n2)
            v = v / math.sqrt(n2)
            if t in (1, 10, 100, 1000, 5000, 10000, 20000):
                rho = np.outer(v, v.conj())
                ref[t] = (bloch_from_rho(rho), logp)
        for dtype in ("fp64", "fp32", "fp16", "bf16"):
            t0 = time.time()
            q = QuatSV(9, dtype, "cpu")
            q.set_amplitudes(psi0)
            rows, ntriv, logp = [], 0, 0.0
            Tq = Tm if dtype in ("fp64", "fp32") else 2000
            for t in range(1, Tq + 1):
                bits, pb = cycle_data_only(q, errs, DEC)
                ntriv += int(any(bits))
                logp += math.log(max(pb, 1e-300))
                if t in ref:
                    b = bloch_of(q)
                    rows.append({"T": t, "bloch": b.tolist(), "d_bloch_vs_exact": float(np.abs(b - ref[t][0]).max()),
                                 "logp_engine": logp, "logp_exact": ref[t][1], "norm2_dev": abs(q.norm2() - 1.0),
                                 "nontrivial_cycles": ntriv})
            out[f"L{L}_{dtype}"] = {"rows": rows, "sec": time.time() - t0}
            r = rows[-1]
            print(f"engine long L={L} {dtype}: T={r['T']} dBloch={r['d_bloch_vs_exact']:.2e} "
                  f"dlogp={abs(r['logp_engine'] - r['logp_exact']):.2e} norm2dev={r['norm2_dev']:.1e} "
                  f"nontrivial={r['nontrivial_cycles']} ({time.time() - t0:.0f}s)", flush=True)
    res["engine_long"] = out


def sec_precision(res):
    """Arithmetic-precision-only stress: no injected error.  Each cycle every data qubit idles through Rz(th) Rz(-th),
    whose only imperfection is the engine's storage rounding; compare QEC projection on/off and a bare qubit."""
    FC = FastCode(CODE)
    DEC = build_decoder(CODE)
    psi0, b0 = init_data(FC)
    out = {}
    T = 1500
    marks = (1, 10, 50, 100, 250, 500, 1000, 1500)
    for dtype in ("fp32", "fp16", "bf16"):
        runs = {}
        for mode in ("qec", "noqec"):
            t0 = time.time()
            q = QuatSV(9, dtype, "cpu")
            q.set_amplitudes(psi0)
            ident = [(1.0, 0.0, 0.0, 0.0)] * 9
            rows, events = [], 0
            for t in range(1, T + 1):
                for k in range(9):
                    th = 0.3 + 0.1 * k
                    q.rz(k, th)
                    q.rz(k, -th)
                if mode == "qec":
                    bits, _ = cycle_data_only(q, ident, DEC)
                    events += int(any(bits))
                if t in marks:
                    b = bloch_of(q)
                    rows.append({"T": t, "bloch": b.tolist(), "dev": float(np.linalg.norm(b - b0)),
                                 "norm2": q.norm2(), "events": events})
            runs[mode] = {"rows": rows, "sec": time.time() - t0}
        q1 = QuatSV(1, dtype, "cpu")
        a = math.cos(math.acos(b0[2]) / 2)
        bb = math.sin(math.acos(b0[2]) / 2) * np.exp(1j * math.atan2(b0[1], b0[0]))
        q1.set_amplitudes(np.array([a, bb]))
        rows = []
        for t in range(1, T + 1):
            q1.rz(0, 0.3)
            q1.rz(0, -0.3)
            if t in marks:
                b = np.array([q1.expect_pauli("X"), q1.expect_pauli("Y"), q1.expect_pauli("Z")]) / max(q1.norm2(), 1e-300)
                rows.append({"T": t, "bloch": b.tolist(), "dev": float(np.linalg.norm(b - b0)), "norm2": q1.norm2()})
        runs["bare"] = {"rows": rows}
        out[dtype] = runs
        print(dtype, {m: [round(r["dev"], 6) for r in v["rows"]] for m, v in runs.items()},
              "events", runs["qec"]["rows"][-1]["events"], flush=True)
    res["precision_only"] = out


if __name__ == "__main__":
    secs = sys.argv[1:] or ["circuit", "static", "engine_long", "varying", "precision"]
    res = load()
    for s in secs:
        t0 = time.time()
        {"circuit": sec_circuit, "static": sec_static, "varying": sec_varying, "engine_long": sec_engine_long,
         "precision": sec_precision}[s](res)
        res.setdefault("timing", {})[s] = time.time() - t0
        save(res)
        print(f"[{s}] done in {time.time() - t0:.1f}s", flush=True)
