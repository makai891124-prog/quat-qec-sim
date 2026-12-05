"""E5: quaternion-based neural surrogate of the logical-qubit dynamics produced by the exact QEC simulation.

Target dynamics: Bloch vector b_t of the encoded (surface-3) logical qubit after t error-correction cycles, computed
exactly (float64) from the deterministic logical channel of E4.  Nothing random is injected: weights are initialised
from a fixed seed, training data come from the exact simulation.

Models (all fp64 except the generic GRU baseline):
  quat_iso   - single damped quaternion a = exp(-g) * exp(v), state q_t = a^t via parallel_quat_scan,
               Bloch(t) = vec(q_t (0,b0) q_t^*)               [4 parameters]  (primitives in quat_prims.py)
  quat_polar - M = R(q_r) R(q_f) diag(exp(-gamma)) R(q_f)^T   [9 parameters], quaternion rotation + anisotropic damping
  linear_ls  - unconstrained 3x3 matrix, least squares       [9 parameters]  (system-identification baseline)
  gru        - generic GRU-cell recurrent net (fp32)           [~13k parameters]  (no algebraic structure)
Train on the first Ttrain cycles, extrapolate to long horizons, compare with the exact P^T.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from quat_prims import quat_mul, quat_exp, parallel_quat_scan  # noqa: E402
from qec import surface3  # noqa: E402
from qec_fast import FastCode  # noqa: E402
import exp_qec2 as E4  # noqa: E402

OUT = os.path.join(HERE, "results", "e5_nn.json")
DT = torch.float64
INPUTS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
T_GRID = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9]


def rot_from_quat(q):
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def prefix_powers(A, T):
    """A^1..A^T by a log-depth parallel scan (same pattern as parallel_quat_scan, here for 3x3 matrices)."""
    cur = A.unsqueeze(0).expand(T, 3, 3).clone()
    d = 1
    while d < T:
        cur = torch.cat([cur[:d], cur[d:] @ cur[:-d]], 0)
        d <<= 1
    return cur


def mat_power(A, T):
    R, base, n = torch.eye(3, dtype=A.dtype), A, int(T)
    while n:
        if n & 1:
            R = base @ R
        base = base @ base
        n >>= 1
    return R


class QuatIso(nn.Module):
    """Isotropic damped quaternion SSM built on the quat_exp / parallel_quat_scan primitives."""

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.v = nn.Parameter(torch.randn(3, generator=g, dtype=DT) * 1e-3)
        self.g = nn.Parameter(torch.tensor(-7.0, dtype=DT))
        self.nparams = 4

    def a(self):
        return torch.exp(-torch.exp(self.g)) * quat_exp(self.v)

    def traj(self, T, B0):
        q = parallel_quat_scan(self.a().reshape(1, 1, 4).expand(1, T, 4))[0]            # (T,4)
        qc = q * torch.tensor([1.0, -1, -1, -1], dtype=DT)
        pure = torch.cat([torch.zeros(B0.shape[0], 1, dtype=DT), B0], -1)                # (n,4)
        out = quat_mul(quat_mul(q[None], pure[:, None]), qc[None])                       # (n,T,4)
        return out[..., 1:]

    def matrix_at(self, T):
        # unit-quaternion power u^T by squaring (renormalised), decay applied analytically: |q_T|^2 = exp(-2 gamma T)
        u = quat_exp(self.v)
        q = torch.tensor([1.0, 0, 0, 0], dtype=DT)
        base, n = u, int(T)
        while n:
            if n & 1:
                q = quat_mul(base, q)
                q = q / torch.linalg.norm(q)
            base = quat_mul(base, base)
            base = base / torch.linalg.norm(base)
            n >>= 1
        return math.exp(-2.0 * float(torch.exp(self.g)) * T) * rot_from_quat(q)


class QuatPolar(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.vr = nn.Parameter(torch.randn(3, generator=g, dtype=DT) * 1e-3)
        self.vf = nn.Parameter(torch.randn(3, generator=g, dtype=DT) * 1e-1)
        self.g = nn.Parameter(torch.full((3,), -7.0, dtype=DT))
        self.nparams = 9

    def A(self):
        Rr = rot_from_quat(quat_exp(self.vr))
        Rf = rot_from_quat(quat_exp(self.vf))
        return Rr @ Rf @ torch.diag(torch.exp(-torch.exp(self.g))) @ Rf.T

    def traj(self, T, B0):
        P = prefix_powers(self.A(), T)
        return torch.einsum("tij,nj->nti", P, B0)

    def matrix_at(self, T):
        return mat_power(self.A(), T)


def fit_matrix_model(model, Y, B0, adam_steps=2500, lbfgs_iters=300, log=None):
    Tn = Y.shape[1]
    scale = 1e6
    groups = [{"params": [p for n, p in model.named_parameters() if n.startswith("v")], "lr": 2e-4},
              {"params": [p for n, p in model.named_parameters() if n.startswith("g")], "lr": 2e-2}]
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_steps, eta_min=1e-3 * 2e-4)
    for it in range(adam_steps):
        opt.zero_grad()
        loss = scale * torch.mean((model.traj(Tn, B0) - Y) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iters, tolerance_grad=1e-30,
                           tolerance_change=1e-40, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        l = scale * torch.mean((model.traj(Tn, B0) - Y) ** 2)
        l.backward()
        return l
    lb.step(closure)
    with torch.no_grad():
        return float(torch.mean((model.traj(Tn, B0) - Y) ** 2))


class GRUNet(nn.Module):
    def __init__(self, hidden=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.cell = nn.GRUCell(3, hidden)
        self.out = nn.Linear(hidden, 3)
        self.hidden = hidden
        self.nparams = sum(p.numel() for p in self.parameters())

    def rollout(self, b0, T):
        b, h, outs = b0, torch.zeros(b0.shape[0], self.hidden), []
        for _ in range(T):
            h = self.cell(b, h)
            b = b + 1e-2 * self.out(h)
            outs.append(b)
        return torch.stack(outs, 1)


def fit_gru(Y, B0, steps=1500, log=None):
    net = GRUNet()
    Yf, B0f = Y.float(), B0.float()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    for it in range(steps):
        opt.zero_grad()
        loss = torch.mean((net.rollout(B0f, Yf.shape[1]) - Yf) ** 2) * 1e4
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return net, float(torch.mean((net.rollout(B0f, Yf.shape[1]) - Yf) ** 2))


def true_traj_static(P, T, v0=INPUTS):
    M, t = P[1:, 1:], P[1:, 0]
    out = np.zeros((len(v0), T, 3))
    cur = v0.copy()
    for k in range(T):
        cur = cur @ M.T + t
        out[:, k] = cur
    return out


def true_at_static(P, T):
    R, base, n = np.eye(4), P.copy(), int(T)
    while n:
        if n & 1:
            R = base @ R
        base = base @ base
        n >>= 1
    return INPUTS @ R[1:, 1:].T + R[1:, 0]


def eval_models(models, truth_at, grid, gru=None):
    """truth_at(T) -> (6,3) exact Bloch vectors.  Returns {name: {T: max_err}} and the exact |b|."""
    res = {k: {} for k in list(models) + (["gru"] if gru is not None else [])}
    mag = {}
    for T in grid:
        tt = truth_at(T)
        if tt is None:
            continue
        mag[T] = float(np.abs(tt).max())
        for name, m in models.items():
            if name == "linear_ls":
                A = torch.tensor(m, dtype=DT)
                pr = (mat_power(A, T) @ torch.tensor(INPUTS, dtype=DT).T).T.numpy()
            else:
                with torch.no_grad():
                    pr = (m.matrix_at(T) @ torch.tensor(INPUTS, dtype=DT).T).T.numpy()
            res[name][T] = float(np.abs(pr - tt).max())
        if gru is not None and T <= 4096:
            with torch.no_grad():
                pr = gru.rollout(torch.tensor(INPUTS, dtype=torch.float32), T)[:, -1].numpy()
            res["gru"][T] = float(np.abs(pr - tt).max())
    return res, mag


def run_case(name, Y_np, truth_at, grid, Ttrain, log):
    t0 = time.time()
    Y = torch.tensor(Y_np[:, :Ttrain], dtype=DT)
    B0 = torch.tensor(INPUTS, dtype=DT)
    out = {"name": name, "Ttrain": Ttrain, "fit": {}, "params": {}}
    models = {}
    for nm, cls, seeds in (("quat_iso", QuatIso, (0,)), ("quat_polar", QuatPolar, (0, 1, 2, 3))):
        ts = time.time()
        best = None
        for sd in seeds:
            mdl = cls(sd)
            mse = fit_matrix_model(mdl, Y, B0)
            if best is None or mse < best[0]:
                best = (mse, mdl, sd)
        mse, mdl, sd = best
        models[nm] = mdl
        out["fit"][nm] = {"train_mse": mse, "sec": time.time() - ts, "nparams": mdl.nparams, "starts": len(seeds),
                          "best_seed": sd}
        log(f"  [{name}] {nm}: train MSE {mse:.3e} (best of {len(seeds)} starts, {time.time() - ts:.0f}s)")
    # least-squares linear system identification (affine bias ignored: it is ~1e-16 for the static channel)
    full = np.concatenate([INPUTS[:, None, :], Y_np[:, :Ttrain]], 1)
    Xm = full[:, :-1].reshape(-1, 3)
    Ym = full[:, 1:].reshape(-1, 3)
    At = np.linalg.lstsq(Xm, Ym, rcond=None)[0].T
    models["linear_ls"] = At
    out["fit"]["linear_ls"] = {"train_mse": float(np.mean((Xm @ At.T - Ym) ** 2)), "nparams": 9}
    ts = time.time()
    gru, gmse = fit_gru(Y, B0)
    out["fit"]["gru"] = {"train_mse": gmse, "sec": time.time() - ts, "nparams": gru.nparams}
    log(f"  [{name}] gru: train MSE {gmse:.3e} ({time.time() - ts:.0f}s)")
    err, mag = eval_models(models, truth_at, grid, gru)
    out["errors"] = {k: {str(T): v for T, v in d.items()} for k, d in err.items()}
    out["truth_max_abs"] = {str(T): v for T, v in mag.items()}
    with torch.no_grad():
        Ap = models["quat_polar"].A().numpy()
        out["params"]["quat_polar_M"] = Ap.tolist()
        out["params"]["quat_iso_decay"] = float(torch.exp(-torch.exp(models["quat_iso"].g)))
        out["params"]["quat_iso_angle"] = float(2 * torch.linalg.norm(models["quat_iso"].v))
    out["params"]["linear_ls_M"] = At.tolist()
    out["params"]["linear_ls_maxeig"] = float(np.abs(np.linalg.eigvals(At)).max())
    out["params"]["quat_polar_maxeig"] = float(np.abs(np.linalg.eigvals(Ap)).max())
    out["sec"] = time.time() - t0
    return out


def main():
    torch.set_num_threads(4)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    logf = open(os.path.join(HERE, "results", "e5_log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    secs = sys.argv[1:] or ["static", "varying"]
    FC = FastCode(surface3())
    if "static" in secs:
        for L in (4, 8, 16, 32):
            P = np.array(FC.ptm(E4.static_errs(L)[None])[0])
            ang, sv = E4.polar_angle(P[1:, 1:])
            log(f"static L={L}: exact sv={sv}, rotation {ang:.4e} rad/cycle")
            Ttrain = 64
            Y = true_traj_static(P, Ttrain)
            case = run_case(f"static_L{L}", Y, lambda T: true_at_static(P, T), T_GRID, Ttrain, log)
            case["exact_sv"] = sv.tolist()
            case["exact_angle"] = ang
            case["exact_M"] = P[1:, 1:].tolist()
            res.setdefault("static", {})[str(L)] = case
            json.dump(res, open(OUT, "w"), indent=1)
    if "varying" in secs:
        L, Tmax = 16, 20000
        grid = [t for t in T_GRID if t <= Tmax]
        ts = sorted(set(range(1, 1025)) | set(grid) | {Tmax})
        t0 = time.time()
        comp, pph = E4.long_compose(FC, Tmax, L, False, 9, ts=ts)
        log(f"varying L={L}: exact composition to T={Tmax} in {time.time() - t0:.0f}s (p_phys={pph:.3e})")
        cache = {t: INPUTS @ c[1:, 1:].T + c[1:, 0] for t, c in comp.items()}
        for Ttrain in (64, 1024):
            Y = np.stack([cache[t] for t in range(1, Ttrain + 1)], 1)
            case = run_case(f"varying_L{L}_train{Ttrain}", Y, lambda T: cache.get(T), grid, Ttrain, log)
            case["bias_max"] = float(max(np.abs(comp[t][1:, 0]).max() for t in grid))
            res.setdefault("varying", {})[f"L{L}_train{Ttrain}"] = case
            json.dump(res, open(OUT, "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
