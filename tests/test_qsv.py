import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from qsv import QuatSV, RefSV, GATE_TABLE  # noqa: E402

GATES1 = ["H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg"]


def random_circuit(n, depth, rng):
    ops = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.35:
            ops.append(("g", rng.choice(GATES1), int(rng.integers(n))))
        elif r < 0.6:
            ax = rng.normal(size=3)
            ops.append(("rot", ax, float(rng.uniform(-np.pi, np.pi)), int(rng.integers(n))))
        elif r < 0.8 and n >= 2:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(("cg", rng.choice(["X", "Z", "Y", "H", "S", "T"]), int(a), int(b)))
        elif r < 0.9 and n >= 2:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(("cp", int(a), int(b), float(rng.uniform(-np.pi, np.pi))))
        elif n >= 3:
            a, b, c = rng.choice(n, 3, replace=False)
            ops.append(("ccx", int(a), int(b), int(c)))
    return ops


def run_pair(n, ops, **kw):
    q = QuatSV(n, **kw)
    r = RefSV(n)
    for op in ops:
        if op[0] == "g":
            q.named(op[1], op[2]); r.gate(op[1], op[2])
        elif op[0] == "rot":
            q.rot(op[3], op[1], op[2]); r.rot(op[3], op[1], op[2])
        elif op[0] == "cg":
            q.named(op[1], op[3], (op[2],)); r.gate(op[1], op[3], (op[2],))
        elif op[0] == "cp":
            q.cphase(op[1], op[2], op[3]); r.cphase(op[1], op[2], op[3])
        elif op[0] == "ccx":
            q.ccx(op[1], op[2], op[3]); r.gate("X", op[3], (op[1], op[2]))
    return q, r


class TestQuatSV(unittest.TestCase):
    def test_random_circuits_match_complex128(self):
        rng = np.random.default_rng(1)
        worst = 0.0
        for n in range(1, 13):
            for _ in range(3):
                ops = random_circuit(n, 60, rng)
                q, r = run_pair(n, ops)
                err = np.max(np.abs(q.amplitudes() - r.flat()))
                worst = max(worst, err)
                self.assertLess(err, 5e-14, (n, err))
        print("worst amplitude error vs complex128:", worst)

    def test_matches_external_exact_sim(self):
        try:
            from exact_reference import ExactStateVectorSim
        except ImportError:
            self.skipTest("optional external simulator 'exact_reference' not available")
        n = 6
        ex = ExactStateVectorSim(n, device="cpu")
        q = QuatSV(n)
        rng = np.random.default_rng(7)
        for _ in range(40):
            k = int(rng.integers(n))
            th = float(rng.uniform(-3, 3))
            ex.rx(k, th); q.rx(k, th)
            ex.rz((k + 1) % n, th / 2); q.rz((k + 1) % n, th / 2)
            ex.cnot(k, (k + 2) % n); q.cx(k, (k + 2) % n)
            ex.h((k + 3) % n); q.h((k + 3) % n)
        ref = ex.state.numpy()
        self.assertLess(np.max(np.abs(q.amplitudes() - ref)), 1e-13)

    def test_swap_and_permute(self):
        q = QuatSV(3)
        q.x(0)
        q.swap(0, 2)
        self.assertAlmostEqual(q.probabilities()[1].item(), 1.0)

    def test_precision_ladder_monotone(self):
        rng = np.random.default_rng(3)
        n = 8
        ops = random_circuit(n, 120, rng)
        errs = {}
        for dt in ["fp64", "fp32", "fp16"]:
            q, r = run_pair(n, ops, dtype=dt)
            errs[dt] = 1 - q.fidelity_with(r.flat()) / max(q.norm2(), 1e-30)
        self.assertLess(errs["fp64"], 1e-25 + 1e-14)
        self.assertLess(errs["fp32"], errs["fp16"])

    def test_quat_prims_scan(self):
        import torch
        from quat_prims import parallel_quat_scan, sequential_quat_scan, quat_exp
        torch.manual_seed(0)
        a = quat_exp(0.3 * torch.randn(2, 37, 3, dtype=torch.float64))
        par, seq = parallel_quat_scan(a), sequential_quat_scan(a)
        self.assertLess((par - seq).abs().max().item(), 1e-13)
        self.assertLess((torch.linalg.norm(par, dim=-1) - 1).abs().max().item(), 1e-13)

    def test_expect_pauli_bell(self):
        q = QuatSV(2)
        q.h(0); q.cx(0, 1)
        self.assertAlmostEqual(q.expect_pauli("ZZ"), 1.0, places=14)
        self.assertAlmostEqual(q.expect_pauli("XX"), 1.0, places=14)
        self.assertAlmostEqual(q.expect_pauli("YY"), -1.0, places=14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
