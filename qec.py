"""QEC on the quaternion float engine: stabilizer codes, deterministic coherent error model, exact logical channels.

Error model (no randomness anywhere)
------------------------------------
The only physical error is the *float-representation (mantissa-rounding) error of quaternion gates*.
Gate k of the program is the ideal unit quaternion Q_k taken from the low-discrepancy R3 (generalised golden ratio) sequence;
the machine implements G_k = renorm(round_m(Q_k)).  The residual E_k = G_k * Q_k^{-1} is a deterministic coherent SU(2) error.
m = number of explicit mantissa bits.  No PRNG, no Gaussian/Pauli noise injection.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qsv import QuatSV, axis_angle_quat, quantize_mantissa  # noqa: E402

CPU = "cpu"

# --------------------------------------------------------------------------- deterministic error model
_G = 1.2207440846057596  # real root of x^4 = x + 1 (R3 sequence constant)
_ALPHA = [1.0 / _G ** i for i in (1, 2, 3)]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def qconj(a):
    return (a[0], -a[1], -a[2], -a[3])


def ideal_quat(k: int):
    u1, u2, u3 = [(0.5 + k * a) % 1.0 for a in _ALPHA]
    z = 2 * u1 - 1
    r = math.sqrt(max(0.0, 1 - z * z))
    ph = 2 * math.pi * u2
    return axis_angle_quat((r * math.cos(ph), r * math.sin(ph), z), 2 * math.pi * u3)


def round_quat(q, m: int):
    t = quantize_mantissa(torch.tensor(q, dtype=torch.float64), m)
    t = t / torch.linalg.norm(t)
    return tuple(float(c) for c in t.tolist())


def error_quat(k: int, m: int):
    """E_k = round_m(Q_k) Q_k^{-1}  (identity for m=None)."""
    q = ideal_quat(k)
    return qmul(round_quat(q, m), qconj(q))


def error_table(n: int, m: int, offset: int = 0):
    return [error_quat(offset + k, m) for k in range(n)]


def p_phys_of(E) -> float:
    """Total Pauli-twirled error probability sin^2(eps/2) = |e_vec|^2 of a coherent SU(2) error."""
    return float(E[1] ** 2 + E[2] ** 2 + E[3] ** 2)


# --------------------------------------------------------------------------- stabilizer codes
@dataclass
class Code:
    name: str
    n: int
    stabs: List[str]
    lx: str
    lz: str
    css: bool = True
    d: int = 3
    note: str = ""
    # filled by build_decoder
    _dec: Dict = field(default_factory=dict, repr=False)


def _s(n, ops):
    s = ["I"] * n
    for k, ch in ops.items():
        s[k] = ch
    return "".join(s)


def pauli_commute(a: str, b: str) -> bool:
    anti = 0
    for x, y in zip(a, b):
        if x != "I" and y != "I" and x != y:
            anti ^= 1
    return anti == 0


def masks(p: str):
    x = z = 0
    for k, ch in enumerate(p):
        if ch in "XY":
            x |= 1 << k
        if ch in "ZY":
            z |= 1 << k
    return x, z


def repetition(d: int) -> Code:
    stabs = [_s(d, {i: "Z", i + 1: "Z"}) for i in range(d - 1)]
    return Code(f"rep{d}", d, stabs, "X" * d, _s(d, {0: "Z"}), True, d, "bit-flip repetition code (protects X errors only)")


def steane() -> Code:
    H = ["0001111", "0110011", "1010101"]
    xs = ["".join("X" if c == "1" else "I" for c in h) for h in H]
    zs = ["".join("Z" if c == "1" else "I" for c in h) for h in H]
    return Code("steane", 7, zs + xs, "X" * 7, "Z" * 7, True, 3, "[[7,1,3]] CSS")


def five() -> Code:
    return Code("five", 5, ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], "XXXXX", "ZZZZZ", False, 3, "[[5,1,3]] perfect code")


def shor() -> Code:
    zs = [_s(9, {i: "Z", i + 1: "Z"}) for i in (0, 1, 3, 4, 6, 7)]
    xs = ["XXXXXXIII", "IIIXXXXXX"]
    return Code("shor9", 9, zs + xs, "Z" * 9, "X" * 9, True, 3, "[[9,1,3]] Shor code")


SURF3_X = [(0, 1, 3, 4), (4, 5, 7, 8), (1, 2), (6, 7)]
SURF3_Z = [(1, 2, 4, 5), (3, 4, 6, 7), (0, 3), (5, 8)]


def surface3() -> Code:
    xs = [_s(9, {k: "X" for k in sup}) for sup in SURF3_X]
    zs = [_s(9, {k: "Z" for k in sup}) for sup in SURF3_Z]
    return Code("surface3", 9, zs + xs, _s(9, {0: "X", 3: "X", 6: "X"}), _s(9, {0: "Z", 1: "Z", 2: "Z"}), True, 3,
                "rotated surface code d=3 (9 data qubits)")


def verify_code(code: Code) -> Dict:
    ok = all(pauli_commute(a, b) for a in code.stabs for b in code.stabs)
    ok &= all(pauli_commute(code.lx, s) and pauli_commute(code.lz, s) for s in code.stabs)
    ok &= not pauli_commute(code.lx, code.lz)
    return {"commutation_ok": bool(ok), "n": code.n, "k": 1, "r": len(code.stabs)}


# --------------------------------------------------------------------------- lookup decoders
def _syndrome_ints(x: np.ndarray, z: np.ndarray, stabs: Sequence[str]) -> np.ndarray:
    syn = np.zeros_like(x)
    for i, s in enumerate(stabs):
        sx, sz = masks(s)
        par = (np.bitwise_count(x & sz) + np.bitwise_count(z & sx)) & 1
        syn |= par.astype(x.dtype) << i
    return syn


def _min_weight_table(keys: np.ndarray, weight: np.ndarray, nsyn: int) -> np.ndarray:
    order = np.lexsort((np.arange(len(keys)), weight, keys))
    ks = keys[order]
    first = np.ones(len(ks), dtype=bool)
    first[1:] = ks[1:] != ks[:-1]
    tab = np.full(nsyn, -1, dtype=np.int64)
    tab[ks[first]] = order[first]
    return tab


def build_decoder(code: Code):
    n = code.n
    stabs = code.stabs
    if code.css:
        zi = [i for i, s in enumerate(stabs) if set(s) <= {"I", "Z"}]
        xi = [i for i, s in enumerate(stabs) if set(s) <= {"I", "X"}]
        allx = np.arange(2 ** n, dtype=np.int64)
        tabs = {}
        for tag, idx, errtype in (("x", zi, "X"), ("z", xi, "Z")):
            sub = [stabs[i] for i in idx]
            if errtype == "X":
                syn = _syndrome_ints(allx, np.zeros_like(allx), sub)
            else:
                syn = _syndrome_ints(np.zeros_like(allx), allx, sub)
            tabs[tag] = (idx, _min_weight_table(syn, np.bitwise_count(allx).astype(np.int64), 2 ** len(sub)))

        def decode(bits: Sequence[int]) -> str:
            out = []
            xm = zm = 0
            for tag in ("x", "z"):
                idx, tab = tabs[tag]
                sidx = sum(int(bits[i]) << j for j, i in enumerate(idx))
                v = int(tab[sidx])
                if tag == "x":
                    xm = v
                else:
                    zm = v
            for k in range(n):
                a, b = (xm >> k) & 1, (zm >> k) & 1
                out.append("Y" if a and b else "X" if a else "Z" if b else "I")
            return "".join(out)
        return decode
    N = 4 ** n
    idx = np.arange(N, dtype=np.int64)
    x = idx & (2 ** n - 1)
    z = idx >> n
    syn = _syndrome_ints(x, z, stabs)
    w = np.bitwise_count(x | z).astype(np.int64)
    tab = _min_weight_table(syn, w, 2 ** len(stabs))

    def decode(bits: Sequence[int]) -> str:
        s = sum(int(b) << i for i, b in enumerate(bits))
        v = int(tab[s])
        xm, zm = v & (2 ** n - 1), v >> n
        return "".join("Y" if (xm >> k) & 1 and (zm >> k) & 1 else "X" if (xm >> k) & 1 else "Z" if (zm >> k) & 1 else "I"
                       for k in range(n))
    return decode


def min_logical_weight(code: Code) -> int:
    """Brute-force distance: lightest Pauli commuting with all stabilizers but anticommuting with lx or lz."""
    n = code.n
    best = n + 1
    N = 4 ** n
    idx = np.arange(N, dtype=np.int64)
    x = idx & (2 ** n - 1)
    z = idx >> n
    syn0 = _syndrome_ints(x, z, code.stabs) == 0
    lx, lz = masks(code.lx), masks(code.lz)
    c1 = ((np.bitwise_count(x & lx[1]) + np.bitwise_count(z & lx[0])) & 1) == 1
    c2 = ((np.bitwise_count(x & lz[1]) + np.bitwise_count(z & lz[0])) & 1) == 1
    cand = syn0 & (c1 | c2)
    return int(np.bitwise_count(x[cand] | z[cand]).min())


# --------------------------------------------------------------------------- code words and logical channel
def codewords(code: Code):
    n = code.n
    for start in range(2 ** n):
        q = QuatSV(n, "fp64", CPU)
        q.set_basis(start)
        for s in code.stabs:
            q.project_pauli(s, +1)
        q.project_pauli(code.lz, +1)
        if q.norm2() > 1e-6:
            q.renormalize()
            c0 = q.amplitudes()
            q1 = q.clone()
            q1.apply_pauli(code.lx)
            c1 = q1.amplitudes()
            return c0, c1
    raise RuntimeError("no code word found")


def _branches(q: QuatSV, stabs: Sequence[str], thresh: float = 1e-28):
    """Exact tree over all syndrome outcomes (no sampling); yields (bits, unnormalised leaf state)."""
    stack = [(0, (), q)]
    while stack:
        i, bits, cur = stack.pop()
        if i == len(stabs):
            yield bits, cur
            continue
        for sgn, b in ((+1, 0), (-1, 1)):
            c = cur.clone()
            p = c.project_pauli(stabs[i], sgn)
            if p > thresh:
                stack.append((i + 1, bits + (b,), c))


BLOCH_INPUTS = {
    "+z": (1, 0), "-z": (0, 1),
    "+x": (1 / math.sqrt(2), 1 / math.sqrt(2)), "-x": (1 / math.sqrt(2), -1 / math.sqrt(2)),
    "+y": (1 / math.sqrt(2), 1j / math.sqrt(2)), "-y": (1 / math.sqrt(2), -1j / math.sqrt(2)),
}


def bloch_from_rho(r):
    return np.array([2 * r[0, 1].real, -2 * r[0, 1].imag, (r[0, 0] - r[1, 1]).real])


def logical_channel(code: Code, errs: Sequence[Tuple[float, float, float, float]], decoder=None, words=None,
                    thresh: float = 1e-28, return_branches: bool = False):
    """One round: coherent error layer -> exact syndrome tree -> lookup correction -> logical output state."""
    decoder = decoder or build_decoder(code)
    c0, c1 = words or codewords(code)
    out = {}
    kraus0 = None
    pbranch = {}
    for name, (a, b) in BLOCH_INPUTS.items():
        q = QuatSV(code.n, "fp64", CPU)
        q.set_amplitudes(a * c0 + b * c1)
        for k, E in enumerate(errs):
            if E is not None:
                q.apply(k, E, 0.0)
        rho = np.zeros((2, 2), dtype=np.complex128)
        for bits, leaf in _branches(q, code.stabs, thresh):
            corr = decoder(bits)
            leaf.apply_pauli(corr)
            amp = leaf.amplitudes()
            v = np.array([np.vdot(c0, amp), np.vdot(c1, amp)])
            rho += np.outer(v, v.conj())
            if name == "+z":
                pbranch[bits] = float(leaf.norm2())
        out[name] = rho
    tr = float(np.mean([r.trace().real for r in out.values()]))
    rv = {k: bloch_from_rho(v) for k, v in out.items()}
    M = np.zeros((3, 3))
    for j, ax in enumerate("xyz"):
        M[:, j] = 0.5 * (rv["+" + ax] - rv["-" + ax])
    t = np.mean([v for v in rv.values()], axis=0)
    res = {"M": M, "t": t, "trace": tr, "p_trivial": pbranch.get(tuple([0] * len(code.stabs)), 0.0)}
    return res


def ptm_metrics(M: np.ndarray):
    tr = float(np.trace(M))
    return {"TrM": tr, "p_eq": (3.0 - tr) / 4.0}  # p_eq = 3/2 * (1 - F_avg), F_avg = (3 + TrM)/6


def bare_channel(E):
    w, x, y, z = E
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R


def poisson_binomial_tail(ps: Sequence[float], thr: int) -> float:
    """P(#flips >= thr) for independent flips with probabilities ps (incoherent reference)."""
    dp = np.zeros(len(ps) + 1)
    dp[0] = 1.0
    for p in ps:
        dp[1:] = dp[1:] * (1 - p) + dp[:-1] * p
        dp[0] *= 1 - p
    return float(dp[thr:].sum())


def qpow(E, L: int):
    """E^L for a unit quaternion (L repeated applications of the same rounded gate)."""
    w = max(-1.0, min(1.0, E[0]))
    ang = 2 * math.acos(w)
    v = np.array(E[1:])
    nv = np.linalg.norm(v)
    if nv < 1e-300:
        return (1.0, 0.0, 0.0, 0.0)
    return axis_angle_quat(v / nv, ang * L)


# --------------------------------------------------------------------------- rotated surface code, general odd d
def surface_layout(d: int):
    xs, zs = [], []
    for r in range(d - 1):
        for c in range(d - 1):
            sup = tuple(sorted((r * d + c, r * d + c + 1, (r + 1) * d + c, (r + 1) * d + c + 1)))
            (xs if (r + c) % 2 == 0 else zs).append(sup)
    for c in range(d - 1):
        if (c + 1) % 2 == 0:  # top boundary, X type
            xs.append((c, c + 1))
        if (d - 1 + c) % 2 == 0:  # bottom boundary, X type
            xs.append(((d - 1) * d + c, (d - 1) * d + c + 1))
    for r in range(d - 1):
        if (r - 1) % 2 == 1:  # left boundary, Z type
            zs.append((r * d, (r + 1) * d))
        if (r + d - 1) % 2 == 1:  # right boundary, Z type
            zs.append((r * d + d - 1, (r + 1) * d + d - 1))
    return xs, zs


def surface_xonly(d: int, ex: Sequence[float]):
    """Rotated surface code d: coherent X-rotations, ideal Z-stabiliser readout, minimum-weight decoding."""
    xs, zs = surface_layout(d)
    assert len(zs) == (d * d - 1) // 2
    return xonly_enum(d * d, zs, tuple(range(d)), ex)


def repetition_xonly(d: int, ex: Sequence[float]):
    zs = [(i, i + 1) for i in range(d - 1)]
    return xonly_enum(d, zs, (0,), ex)


def xonly_enum(n: int, zs, zl_support, ex: Sequence[float]):
    """Exact logical channel under coherent X-rotations exp(-i a_k X_k) (sin a_k = ex_k) on n qubits, ideal Z-stabiliser
    readout and minimum-weight decoding.  Enumerates all 2^n X-error patterns with their quaternion-product
    (cos, -i sin) coefficients (pure float arithmetic); K_s = alpha_s I + beta_s X_L for every syndrome s."""
    ex = np.asarray(ex, dtype=np.float64)
    w0 = np.sqrt(1 - ex * ex)
    qsyn = np.zeros(n, dtype=np.int64)
    for i, sup in enumerate(zs):
        for k in sup:
            qsyn[k] |= 1 << i
    ql = np.zeros(n, dtype=np.int64)
    for c in zl_support:
        ql[c] = 1  # X errors overlapping the logical-Z support flip the logical class
    groups = []
    lo = 0
    sizes = [n // 3, n // 3, n - 2 * (n // 3)]
    for sz in sizes:
        idx = np.arange(2 ** sz, dtype=np.int64)
        syn = np.zeros_like(idx)
        lb = np.zeros_like(idx)
        wt = np.zeros_like(idx)
        mag = np.ones(2 ** sz)
        for j in range(sz):
            k = lo + j
            bit = (idx >> j) & 1
            syn ^= bit * qsyn[k]
            lb ^= bit * ql[k]
            wt += bit
            mag *= np.where(bit == 1, ex[k], w0[k])
        groups.append((syn, lb, wt, mag))
        lo += sz
    nsyn = 2 ** len(zs)
    S = np.zeros((2, nsyn), dtype=np.complex128)
    P = np.zeros((2, nsyn))  # incoherent (Pauli-twirled) probabilities of the same patterns
    minw = np.full((2, nsyn), 10 ** 6, dtype=np.int64)
    phase = [1, -1j, -1, 1j]
    g1, g2, g3 = groups
    syn12 = g1[0][:, None] ^ g2[0][None, :]
    lb12 = g1[1][:, None] ^ g2[1][None, :]
    wt12 = g1[2][:, None] + g2[2][None, :]
    mg12 = g1[3][:, None] * g2[3][None, :]
    for i3 in range(len(g3[0])):
        s = syn12 ^ g3[0][i3]
        lbit = lb12 ^ g3[1][i3]
        wt = wt12 + g3[2][i3]
        mg = mg12 * g3[3][i3]
        ph = np.array(phase)[wt % 4]
        key = (lbit * nsyn + s).ravel()
        cnt_re = np.bincount(key, weights=(mg * ph.real).ravel(), minlength=2 * nsyn)
        cnt_im = np.bincount(key, weights=(mg * ph.imag).ravel(), minlength=2 * nsyn)
        S += (cnt_re + 1j * cnt_im).reshape(2, nsyn)
        P += np.bincount(key, weights=(mg * mg).ravel(), minlength=2 * nsyn).reshape(2, nsyn)
        mw = np.full(2 * nsyn, 10 ** 6, dtype=np.int64)
        np.minimum.at(mw, key, wt.ravel())
        minw = np.minimum(minw, mw.reshape(2, nsyn))
    cstar = (minw[1] < minw[0]).astype(np.int64)  # ties -> trivial class
    ar = np.arange(nsyn)
    alpha = S[cstar, ar]
    beta = S[1 - cstar, ar]
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Ks = alpha[:, None, None] * np.eye(2)[None] + beta[:, None, None] * X[None]
    pr = (np.abs(alpha) ** 2 + np.abs(beta) ** 2)
    out = {}
    for name, (a, b) in BLOCH_INPUTS.items():
        v = np.array([a, b], dtype=np.complex128)
        kv = Ks @ v
        rho = np.einsum("si,sj->ij", kv, kv.conj())
        out[name] = bloch_from_rho(rho)
    M = np.zeros((3, 3))
    for j, ax in enumerate("xyz"):
        M[:, j] = 0.5 * (out["+" + ax] - out["-" + ax])
    p_eq = float((np.abs(beta) ** 2).sum() / pr.sum())  # = (3 - Tr M)/4 for K_s = alpha I + beta X_L, without cancellation
    p_inc = float(P[1 - cstar, ar].sum())  # logical-flip probability if the same X errors were incoherent flips
    return {"M": M, "p_eq": p_eq, "p_eq_ptm": (3.0 - float(np.trace(M))) / 4.0, "trace": float(pr.sum()), "p_inc": p_inc,
            "phi_L": float(math.atan2(M[2, 1], M[1, 1]))}
