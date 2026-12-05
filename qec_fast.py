"""Fast exact logical-channel evaluation for stabilizer codes (dense complex128 accelerator).

The quaternion float engine (qsv.py / qec.logical_channel) is the reference simulator.  This module computes the *same*
object -- the exact per-cycle logical channel of 'coherent error layer -> ideal syndrome extraction -> lookup correction' --
as a set of 2x2 Kraus operators K_s = <c_a| C_s P_s U |c_b>, batched over many error layers so that 1e5-cycle runs are
affordable.  Cross-validated against the engine in exp_qec2.py (agreement ~1e-13).  No randomness anywhere.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qec import Code, build_decoder, codewords, ideal_quat, _ALPHA, quantize_mantissa  # noqa: E402

SIG = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=np.complex128)


def _pauli_data(pauli: str, n: int):
    xm = zm = ny = 0
    for k, ch in enumerate(pauli):
        b = 1 << (n - 1 - k)  # qubit 0 = most significant bit, as in the engine
        if ch in "XY":
            xm |= b
        if ch in "ZY":
            zm |= b
        if ch == "Y":
            ny += 1
    idx = np.arange(2 ** n, dtype=np.int64)
    sgn = 1 - 2 * (np.bitwise_count(idx & zm).astype(np.int64) & 1)
    ph = (1j) ** ny * sgn
    return idx, idx ^ xm, ph


def apply_pauli_vec(v: np.ndarray, pauli: str, n: int) -> np.ndarray:
    idx, tgt, ph = _pauli_data(pauli, n)
    out = np.empty_like(v)
    out[tgt] = (ph.reshape((-1,) + (1,) * (v.ndim - 1)) * v)[idx]
    return out


class FastCode:
    def __init__(self, code: Code):
        self.code = code
        self.n = code.n
        n = self.n
        c0, c1 = codewords(code)
        self.cw = np.stack([c0, c1], axis=1)  # (N, 2)
        dec = build_decoder(code)
        r = len(code.stabs)
        self.nsyn = 2 ** r
        W = np.zeros((self.nsyn, 2, 2 ** n), dtype=np.complex128)
        stab_data = [_pauli_data(s, n) for s in code.stabs]
        for s in range(self.nsyn):
            bits = tuple((s >> i) & 1 for i in range(r))
            corr = dec(bits)
            v = apply_pauli_vec(self.cw, corr, n)  # C_s |c_b>  (Pauli is Hermitian)
            for i, (idx, tgt, ph) in enumerate(stab_data):
                sv = np.empty_like(v)
                sv[tgt] = (ph[:, None] * v)[idx]
                v = 0.5 * (v + (-1.0 if bits[i] else 1.0) * sv)
            W[s] = v.T
        self.Wc = np.conj(W)  # K_s[a,b] = sum_i conj(W[s,a,i]) (U c_b)[i]

    @staticmethod
    def su2(errs: np.ndarray) -> np.ndarray:
        w, x, y, z = errs[..., 0], errs[..., 1], errs[..., 2], errs[..., 3]
        U = np.empty(errs.shape[:-1] + (2, 2), dtype=np.complex128)
        U[..., 0, 0] = w - 1j * z
        U[..., 0, 1] = -1j * x - y
        U[..., 1, 0] = -1j * x + y
        U[..., 1, 1] = w + 1j * z
        return U

    def kraus(self, errs: np.ndarray) -> np.ndarray:
        """errs: (B, n, 4) unit quaternions -> Kraus operators (B, nsyn, 2, 2)."""
        B, n = errs.shape[0], self.n
        U = self.su2(errs)
        st = np.broadcast_to(self.cw, (B,) + self.cw.shape).copy().reshape((B,) + (2,) * n + (2,))
        for q in range(n):
            st = np.moveaxis(np.einsum("bij,bj...->bi...", U[:, q], np.moveaxis(st, q + 1, 1)), 1, q + 1)
        st = st.reshape(B, 2 ** n, 2)
        return np.einsum("sai,bic->bsac", self.Wc, st)

    def ptm(self, errs: np.ndarray) -> np.ndarray:
        """Affine Pauli transfer matrices (B, 4, 4): Lambda_ij = 1/2 sum_s Tr(sigma_i K_s sigma_j K_s^dag)."""
        K = self.kraus(errs)
        T = 0.5 * np.einsum("iab,Bsbc,jcd,Bsad->Bij", SIG, K, SIG, np.conj(K), optimize=True)
        return T.real

    def ptm_batched(self, errs: np.ndarray, chunk: int = 128) -> np.ndarray:
        out = []
        for i in range(0, errs.shape[0], chunk):
            out.append(self.ptm(errs[i:i + chunk]))
        return np.concatenate(out, axis=0)


# ------------------------------------------------------------------ vectorised deterministic error sequences
def ideal_quat_vec(k: np.ndarray) -> np.ndarray:
    u = [(0.5 + k.astype(np.float64) * a) % 1.0 for a in _ALPHA]
    z = 2 * u[0] - 1
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    ph = 2 * np.pi * u[1]
    ang = 2 * np.pi * u[2]
    n = np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=-1)
    h = ang / 2
    return np.concatenate([np.cos(h)[..., None], np.sin(h)[..., None] * n], axis=-1)


def _qmul_vec(a, b):
    aw, ax, ay, az = [a[..., i] for i in range(4)]
    bw, bx, by, bz = [b[..., i] for i in range(4)]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def _round_m(x: np.ndarray, m: int) -> np.ndarray:
    mant, ex = np.frexp(x)
    return np.ldexp(np.rint(mant * 2.0 ** (m + 1)) / 2.0 ** (m + 1), ex)


def error_quats(k: np.ndarray, m: int) -> np.ndarray:
    """E_k = round_m(Q_k) Q_k^-1 for an array of gate indices (vectorised twin of qec.error_quat)."""
    q = ideal_quat_vec(k)
    g = _round_m(q, m)
    g = g / np.linalg.norm(g, axis=-1, keepdims=True)
    qc = q * np.array([1, -1, -1, -1.0])
    return _qmul_vec(g, qc)


def qpow_vec(E: np.ndarray, L: float) -> np.ndarray:
    w = np.clip(E[..., 0], -1.0, 1.0)
    v = E[..., 1:]
    nv = np.linalg.norm(v, axis=-1)
    ang = np.arctan2(nv, w) * L  # half-angle times L
    safe = np.where(nv > 1e-300, nv, 1.0)
    axis = v / safe[..., None]
    out = np.concatenate([np.cos(ang)[..., None], np.sin(ang)[..., None] * axis], axis=-1)
    out[nv <= 1e-300] = np.array([1.0, 0, 0, 0])
    return out


def affine_compose(P: np.ndarray, upto: Sequence[int] | None = None) -> np.ndarray:
    """Cumulative products of affine PTMs: C_t = P_t ... P_1 (P: (T,4,4)); returns C at the requested times (1-based)."""
    cur = np.eye(4)
    want = set(upto) if upto is not None else None
    out = []
    for t in range(P.shape[0]):
        cur = P[t] @ cur
        if want is None or (t + 1) in want:
            out.append(cur.copy())
    return np.stack(out)
