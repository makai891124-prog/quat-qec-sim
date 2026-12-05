"""E3-A: code-capacity QEC on the quaternion float engine.

Error source: only the deterministic float-rounding residual E_k = round_m(Q_k) Q_k^-1 of quaternion gates (no noise injection).
Everything is exact (syndrome tree / pattern enumeration), no Monte-Carlo sampling.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qec import (error_table, qpow, p_phys_of, repetition, steane, five, shor, surface3, verify_code,  # noqa: E402
                 min_logical_weight, logical_channel, ptm_metrics, bare_channel, poisson_binomial_tail,
                 repetition_xonly, surface_xonly, build_decoder, codewords)

OUT = os.path.join(HERE, "results", "e3_qec.json")
M_BITS = 5
OFFSET = 1
LS = [1, 2, 4, 8, 16, 32, 64]
res = {"m_bits": M_BITS, "offset": OFFSET, "Ls": LS}


def slope(x, y):
    x, y = np.log(np.array(x)), np.log(np.array(y))
    return float(np.polyfit(x, y, 1)[0])


# ------------------------------------------------------------------ A. code verification
t0 = time.time()
codes = {"rep3": repetition(3), "steane": steane(), "five": five(), "shor9": shor(), "surface3": surface3()}
ver = {}
for name, c in codes.items():
    v = verify_code(c)
    v["distance_bruteforce"] = min_logical_weight(c) if c.n <= 9 else None
    ver[name] = v
    print(name, v, flush=True)
res["verification"] = ver

# ------------------------------------------------------------------ B. float-rounding error model: all codes, p_L vs L
tab = error_table(32, M_BITS, OFFSET)
res["error_table_head"] = [list(map(float, e)) for e in tab[:4]]
res["p_phys_single"] = [p_phys_of(e) for e in tab[:9]]


def full_errs(n, L):
    return [qpow(e, L) for e in tab[:n]]


scan = {}
for name in ("steane", "five", "shor9", "surface3"):
    c = codes[name]
    dec = build_decoder(c)
    words = codewords(c)
    rows = []
    for L in LS:
        t1 = time.time()
        errs = full_errs(c.n, L)
        pp = float(np.mean([p_phys_of(e) for e in errs]))
        r = logical_channel(c, errs, decoder=dec, words=words)
        pl = ptm_metrics(r["M"])["p_eq"]
        bare = (3.0 - float(np.trace(bare_channel(errs[0])))) / 4.0
        rows.append({"L": L, "p_phys": pp, "p_bare_q0": bare, "p_L": pl, "trace": r["trace"],
                     "p_trivial": r["p_trivial"], "M": r["M"].tolist(), "sec": time.time() - t1})
        print(f"{name} L={L:3d} p_phys={pp:.3e} p_L={pl:.3e} bare={bare:.3e} tr={r['trace']:.12f} {time.time() - t1:.1f}s", flush=True)
    sel = [r for r in rows if r["p_L"] > 1e-14 and r["p_phys"] < 0.02]
    scan[name] = {"rows": rows, "exponent_pL_vs_pphys": slope([r["p_phys"] for r in sel], [r["p_L"] for r in sel])}
    print(name, "exponent", scan[name]["exponent_pL_vs_pphys"], flush=True)
res["full_su2_codes"] = scan

# X-only (bit-flip) channels with the x-component of the same rounding errors: repetition d and rotated surface d
xs = {}
for L in LS:
    ex = np.array([qpow((math.sqrt(1 - e[1] ** 2), e[1], 0, 0), L)[1] for e in tab[:25]])
    row = {"L": L, "p_phys": float(np.mean(ex[:25] ** 2)), "rep": {}, "surface": {}}
    for d in (3, 5, 7, 9, 11, 13, 15):
        r = repetition_xonly(d, ex[:d])
        pb = poisson_binomial_tail(list(ex[:d] ** 2), (d + 1) // 2)
        row["rep"][d] = {"p_phys": float(np.mean(ex[:d] ** 2)), "p_L": r["p_eq"], "p_inc": r["p_inc"], "p_inc_ref": pb,
                         "phi_L": r["phi_L"], "trace": r["trace"]}
    for d in (3, 5):
        r = surface_xonly(d, ex[:d * d])
        row["surface"][d] = {"p_phys": float(np.mean(ex[:d * d] ** 2)), "p_L": r["p_eq"], "p_inc": r["p_inc"],
                             "phi_L": r["phi_L"], "trace": r["trace"]}
    xs[L] = row
    print(f"L={L:3d} rep:", {d: f"{v['p_L']:.2e}" for d, v in row["rep"].items()},
          "surf:", {d: f"{v['p_L']:.2e}/{v['p_inc']:.2e}" for d, v in row["surface"].items()}, flush=True)
res["xonly_float_model"] = {str(k): v for k, v in xs.items()}

# engine route vs enumeration cross-check (rep5 + surface3)
ex = np.array([qpow((math.sqrt(1 - e[1] ** 2), e[1], 0, 0), 8)[1] for e in tab[:25]])
chk = {}
for name, d, f in (("rep5", 5, repetition_xonly), ("surface3", 3, surface_xonly)):
    c = repetition(5) if name == "rep5" else surface3()
    n = c.n
    errs = [(math.sqrt(1 - x * x), x, 0, 0) for x in ex[:n]]
    r1 = logical_channel(c, errs)
    r2 = f(d, ex[:n])
    chk[name] = float(np.abs(r1["M"] - r2["M"]).max())
res["engine_vs_enumeration_maxdiff"] = chk
print("engine vs enum", chk, flush=True)

# ------------------------------------------------------------------ C. homogeneous coherent angle sweep (Lambda, threshold, matched Lambda)
ps = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
hom = {"p": ps, "rep": {}, "surface": {}}
for d in (3, 5, 7, 9, 11, 13, 15, 17, 19, 21):
    hom["rep"][d] = {"p_L": [], "p_inc": []}
    for p in ps:
        r = repetition_xonly(d, [math.sqrt(p)] * d)
        hom["rep"][d]["p_L"].append(r["p_eq"])
        hom["rep"][d]["p_inc"].append(r["p_inc"])
    print("rep", d, [f"{v:.2e}" for v in hom["rep"][d]["p_L"]], flush=True)
for d in (3, 5):
    hom["surface"][d] = {"p_L": [], "p_inc": [], "phi_L": []}
    for p in ps:
        r = surface_xonly(d, [math.sqrt(p)] * (d * d))
        hom["surface"][d]["p_L"].append(r["p_eq"])
        hom["surface"][d]["p_inc"].append(r["p_inc"])
        hom["surface"][d]["phi_L"].append(r["phi_L"])
    print("surf", d, [f"{v:.2e}" for v in hom["surface"][d]["p_L"]], flush=True)
res["homogeneous_sweep"] = hom


def lam(p):
    a = surface_xonly(3, [math.sqrt(p)] * 9)["p_eq"]
    b = surface_xonly(5, [math.sqrt(p)] * 25)["p_eq"]
    return a / b, a, b


# matched Lambda: p at which Lambda(3->5) = 2.14 (Google Willow), 1.40 (Zuchongzhi 3.2), 12 (Quantinuum colour code)
matched = {}
for target in (1.40, 2.14, 4.0, 12.0):
    lo, hi = 1e-4, 0.2
    # Lambda decreases with p in this range
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        L_, a, b = lam(mid)
        if L_ > target:
            lo = mid
        else:
            hi = mid
    L_, a, b = lam(lo)
    matched[str(target)] = {"p": lo, "Lambda": L_, "p_L3": a, "p_L5": b}
    print("matched Lambda", target, matched[str(target)], flush=True)
res["matched_lambda"] = matched

# surface (X-only, coherent) crossing of d=3 and d=5
lo, hi = 0.01, 0.4
for _ in range(40):
    mid = 0.5 * (lo + hi)
    L_, a, b = lam(mid)
    if L_ > 1:
        lo = mid
    else:
        hi = mid
res["surface_crossing_p"] = lo
print("surface d=3/5 coherent crossing p =", lo, flush=True)

res["total_sec"] = time.time() - t0
with open(OUT, "w") as f:
    json.dump(res, f, indent=1, default=float)
print("done", res["total_sec"], "s", flush=True)
