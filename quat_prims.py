"""Minimal quaternion primitives used by the E5 surrogate models (exp_nn.py).

Self-contained: only torch is required. Quaternions are tensors of shape (..., 4) = (w, x, y, z).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def quat_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Hamilton product p * q."""
    pw, px, py, pz = p.unbind(dim=-1)
    qw, qx, qy, qz = q.unbind(dim=-1)
    return torch.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        dim=-1,
    )


def quat_exp(v: torch.Tensor, alpha: torch.Tensor | None = None) -> torch.Tensor:
    """exp(v) for a pure-imaginary v of shape (..., 3); optionally damped by exp(-softplus(alpha)).

    A unit quaternion exp(v) rotates Bloch vectors by the angle 2*|v| about v/|v|.
    sin(r)/r uses a Taylor series near r = 0 so that gradients stay finite.
    """
    r2 = torch.sum(v * v, dim=-1, keepdim=True)
    r = torch.sqrt(r2 + 1e-30)
    small = r < 1e-4
    sinc_r = torch.where(small, 1.0 - r2 / 6.0 + (r2 * r2) / 120.0, torch.sin(r) / r)
    q = torch.cat([torch.cos(r), sinc_r * v], dim=-1)
    if alpha is not None:
        q = torch.exp(-F.softplus(alpha)) * q
    return q


def parallel_quat_scan(a_seq: torch.Tensor) -> torch.Tensor:
    """Prefix products q_t = a_t * a_{t-1} * ... * a_0 in O(log T) depth. Shape (B, T, 4) -> (B, T, 4)."""
    _, T, _ = a_seq.shape
    cur = a_seq
    d = 1
    while d < T:
        updated = quat_mul(cur[:, d:, :], cur[:, :-d, :])
        cur = torch.cat([cur[:, :d, :], updated], dim=1)
        d <<= 1
    return cur


def sequential_quat_scan(a_seq: torch.Tensor) -> torch.Tensor:
    """O(T) reference scan, used by the tests to check parallel_quat_scan."""
    _, T, _ = a_seq.shape
    state = a_seq[:, 0, :]
    outs = [state]
    for t in range(1, T):
        state = quat_mul(a_seq[:, t, :], state)
        outs.append(state)
    return torch.stack(outs, dim=1)
