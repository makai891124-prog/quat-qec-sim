"""E1: engine verification against complex128 references and performance benchmark."""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

from qsv import QuatSV, RefSV  # noqa: E402
from test_qsv import random_circuit, run_pair  # noqa: E402

OUT = os.path.join(HERE, "results")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def verify():
    rng = np.random.default_rng(2024)
    rows = []
    for n in [2, 4, 6, 8, 10, 12, 14, 16, 18]:
        depth = 40 * n
        ops = random_circuit(n, depth, rng)
        q, r = run_pair(n, ops)
        err = float(np.max(np.abs(q.amplitudes() - r.flat())))
        rows.append({"n": n, "gates": len(ops), "max_amp_err": err, "norm_drift": abs(q.norm2() - 1.0)})
        print(f"verify n={n:2d} gates={len(ops):4d} max|dpsi|={err:.2e} |norm-1|={rows[-1]['norm_drift']:.2e}")
    return rows


def precision_ladder():
    rng = np.random.default_rng(11)
    n = 10
    ops = random_circuit(n, 400, rng)
    ref_q, ref = run_pair(n, ops)
    psi = ref.flat()
    rows = []
    configs = [("fp64", None), ("fp32", None), ("fp16", None), ("bf16", None),
               ("fp64", 23), ("fp64", 10), ("fp64", 7), ("fp64", 4), ("fp64", 3), ("fp64", 2)]
    for dt, gb in configs:
        q, _ = run_pair(n, ops, dtype=dt, gate_bits=gb)
        nrm = q.norm2()
        fid = q.fidelity_with(psi) / nrm
        rows.append({"dtype": dt, "gate_bits": gb, "infidelity": float(1 - fid), "norm2": nrm, "gates": len(ops)})
        print(f"ladder dtype={dt} gate_bits={gb}: 1-F={1-fid:.3e}  norm2={nrm:.6f}")
    return rows


def local_cross():
    """Optional cross-check against an external exact simulator exposing ``exact_reference.ExactStateVectorSim``
    (not part of this repository). Skipped when the module is not importable."""
    try:
        from exact_reference import ExactStateVectorSim
    except ImportError:
        print("exact_reference not available: skipping the optional external cross-check")
        return []
    out = []
    for n in [8, 12, 16]:
        rng = np.random.default_rng(n)
        ex = ExactStateVectorSim(n, device="cpu")
        q = QuatSV(n)
        for _ in range(60 * n):
            k = int(rng.integers(n))
            th = float(rng.uniform(-3, 3))
            ex.rx(k, th); q.rx(k, th)
            ex.rz((k + 1) % n, th / 2); q.rz((k + 1) % n, th / 2)
            ex.cnot(k, (k + 2) % n); q.cx(k, (k + 2) % n)
            ex.h((k + 3) % n); q.h((k + 3) % n)
        err = float(np.max(np.abs(q.amplitudes() - ex.state.numpy().reshape(-1))))
        out.append({"n": n, "max_amp_err": err})
        print(f"local ExactStateVectorSim n={n}: max err {err:.2e}")
    return out


def bench():
    rows = []
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        for dt in ["fp64", "fp32"]:
            for n in [16, 20, 22, 24, 26]:
                if dev == "cpu" and n > 24:
                    continue
                if dev == "cuda" and dt == "fp64" and n > 26:
                    continue
                try:
                    q = QuatSV(n, dt, dev)
                    for k in range(n):
                        q.h(k)
                    sync()
                    reps = 5
                    t0 = time.perf_counter()
                    for r in range(reps):
                        for k in range(n):
                            q.rx(k, 0.3)
                        for k in range(0, n - 1):
                            q.cx(k, k + 1)
                    sync()
                    dt_s = time.perf_counter() - t0
                    ng = reps * (n + n - 1)
                    amp_updates = ng * (2 ** n)
                    rows.append({"device": dev, "dtype": dt, "n": n, "gates_per_s": ng / dt_s,
                                 "state_MB": q.state.numel() * q.state.element_size() / 2**20,
                                 "Gamp_per_s": amp_updates / dt_s / 1e9})
                    print(f"bench {dev} {dt} n={n}: {ng/dt_s:8.1f} gates/s  state {rows[-1]['state_MB']:.0f} MB  {rows[-1]['Gamp_per_s']:.2f} Gamp/s")
                    del q
                    if dev == "cuda":
                        torch.cuda.empty_cache()
                except RuntimeError as e:
                    print("bench fail", dev, dt, n, str(e)[:80])
    return rows


if __name__ == "__main__":
    res = {"verify": verify(), "precision_ladder": precision_ladder(), "local_cross": local_cross(), "bench": bench()}
    with open(os.path.join(OUT, "e1_engine.json"), "w") as f:
        json.dump(res, f, indent=1)
