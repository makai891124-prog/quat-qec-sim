"""Figures for the report (PNG, Chinese labels via Microsoft YaHei). Usage: python make_figs.py [fig ...]"""
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "fig")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                     "font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "legend.fontsize": 8})
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def J(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("wrote", name)


def fig_e1():
    e1 = J("e1_engine.json")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    lad = e1["precision_ladder"]
    lab = [r["dtype"] if r["gate_bits"] is None else f"{r['gate_bits']}位尾数" for r in lad]
    val = [max(abs(r["infidelity"]), 1e-16) for r in lad]
    ax[0].barh(range(len(lad)), val, color=[C[0] if r["gate_bits"] is None else C[1] for r in lad])
    ax[0].set_yticks(range(len(lad)))
    ax[0].set_yticklabels(lab)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("1 − F  (n=10, 400 门)")
    ax[0].set_title("(a) 精度阶梯：唯一的误差来源")
    ax[0].invert_yaxis()
    v = e1["verify"]
    ax[1].semilogy([r["n"] for r in v], [max(r["max_amp_err"], 1e-17) for r in v], "o-", label="最大振幅误差")
    ax[1].semilogy([r["n"] for r in v], [max(r["norm_drift"], 1e-17) for r in v], "s-", label="范数漂移")
    ax[1].set_xlabel("量子比特数 n")
    ax[1].set_title("(b) 与 complex128 参考一致 (fp64)")
    ax[1].legend()
    b = e1["bench"]
    for i, (dev, dt) in enumerate(sorted({(r["device"], r["dtype"]) for r in b})):
        rows = sorted([r for r in b if r["device"] == dev and r["dtype"] == dt], key=lambda r: r["n"])
        ax[2].semilogy([r["n"] for r in rows], [r["gates_per_s"] for r in rows], "o-", label=f"{dev} {dt}")
    ax[2].set_xlabel("量子比特数 n")
    ax[2].set_ylabel("门/秒")
    ax[2].set_title("(c) 吞吐 (RTX 4070 Ti SUPER)")
    ax[2].legend()
    fig.tight_layout()
    save(fig, "fig_e1")


def fig_e2():
    e2 = J("e2_algos.json")
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    g = [r for r in e2["grover"] if r["dtype"] == "fp64"]
    ax[0, 0].semilogy([r["n"] for r in g], [max(r["max_abs_err"], 1e-16) for r in g], "o-")
    ax[0, 0].set_xlabel("n")
    ax[0, 0].set_ylabel("max |P_sim − sin²((2k+1)θ)|")
    ax[0, 0].set_title("(a) Grover 最优轮数，fp64")
    for r, c in zip(e2["grover_long"], C):
        ks = np.array(r["ks"])
        err = np.abs(np.array(r["p_sim"]) - np.array(r["p_th"]))
        lab = r["dtype"] if r["gate_bits"] is None else f"gb{r['gate_bits']}"
        ax[0, 1].semilogy(ks, np.maximum(err, 1e-16), color=c, label=lab)
    ax[0, 1].set_xlabel("Grover 迭代数 (n=14, 3×最优)")
    ax[0, 1].set_ylabel("|P_sim − P_theory|")
    ax[0, 1].set_title("(b) 长序列：精度决定漂移")
    ax[0, 1].legend()
    sh = e2["shor"]
    ax[0, 2].bar(range(len(sh)), [r["P_factor"] for r in sh], color=C[2], label="P(分解成功) 模拟")
    ax[0, 2].plot(range(len(sh)), [r["P_period_recovered_theory"] for r in sh], "k_", ms=18, mew=2, label="理论")
    ax[0, 2].set_xticks(range(len(sh)))
    ax[0, 2].set_xticklabels([f"N={r['N']}\n({r['qubits']}q)" for r in sh], fontsize=7)
    ax[0, 2].set_ylim(0.6, 1.02)
    ax[0, 2].set_title("(c) Shor：模拟 vs 理论")
    ax[0, 2].legend()
    rc = e2["rcs"]["configs"]
    for r, c in zip(rc, C * 2):
        lab = r["dtype"] if r["gate_bits"] is None else f"gb{r['gate_bits']}"
        if lab in ("fp64", "fp32", "fp16", "bf16", "gb6", "gb4", "gb3", "gb2"):
            ax[1, 0].plot(range(1, len(r["F_xeb"]) + 1), r["F_xeb"], label=lab)
    ax[1, 0].set_xlabel("RCS 深度 d (4×5 网格)")
    ax[1, 0].set_ylabel("F_XEB")
    ax[1, 0].set_title("(d) 随机电路采样的 XEB 保真度")
    ax[1, 0].legend(ncol=2)
    for r, c in zip(e2["otoc"], C):
        lab = r["dtype"] if r["gate_bits"] is None else f"gb{r['gate_bits']}"
        ax[1, 1].plot([x["t"] for x in r["rows"]], [x["otoc"] for x in r["rows"]], "o-", ms=3, color=c, label=f"n=16 {lab}")
    r = e2["otoc_n22"]["rows"]
    ax[1, 1].plot([x["t"] for x in r], [x["otoc"] for x in r], "k^--", ms=3, label="n=22 fp64")
    ax[1, 1].set_xlabel("Floquet 步数 t")
    ax[1, 1].set_ylabel("OTOC")
    ax[1, 1].set_title("(e) OTOC（类“量子回声”）")
    ax[1, 1].legend()
    ax[1, 2].semilogy([x["t"] for x in e2["otoc"][0]["rows"]], [max(abs(1 - x["echo"]), 1e-17) for x in e2["otoc"][0]["rows"]], "o-", label=e2["otoc"][0]["dtype"])
    for r in e2["otoc"][1:]:
        lab = r["dtype"] if r["gate_bits"] is None else f"gb{r['gate_bits']}"
        ax[1, 2].semilogy([x["t"] for x in r["rows"]], [max(abs(1 - x["echo"]), 1e-17) for x in r["rows"]], "o-", label=lab)
    ax[1, 2].set_xlabel("t")
    ax[1, 2].set_ylabel("|1 − 回声|")
    ax[1, 2].set_title("(f) Loschmidt 回声偏离 (n=16)")
    ax[1, 2].legend()
    fig.tight_layout()
    save(fig, "fig_e2")


def fig_e3():
    e3 = J("e3_qec.json")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for (nm, d), c in zip(e3["full_su2_codes"].items(), C):
        rows = d["rows"]
        ax[0].loglog([r["p_phys"] for r in rows], [r["p_L"] for r in rows], "o-", ms=3, color=c,
                     label=f"{nm} (斜率 {d['exponent_pL_vs_pphys']:.2f})")
    x = np.array([2e-5, 0.2])
    ax[0].loglog(x, x, "k--", lw=0.8, label="盈亏平衡 p_L = p_phys")
    ax[0].loglog(x, 30 * x ** 2, ":", color="gray", label="∝ p²")
    ax[0].set_xlabel("平均物理错误 p_phys")
    ax[0].set_ylabel("逻辑错误 p_L")
    ax[0].set_title("(a) d=3 码，完整 SU(2) 相干错误")
    ax[0].legend()
    hs = e3["homogeneous_sweep"]
    p = np.array(hs["p"])
    for d, c in zip(["3", "5", "9", "15", "21"], C):
        ax[1].loglog(p, np.maximum(hs["rep"][d]["p_L"], 1e-45), color=c, label=f"重复码 d={d}")
    for d, ls in (("3", "--"), ("5", ":")):
        ax[1].loglog(p, hs["surface"][d]["p_L"], "k" + ls, label=f"表面码 d={d} (X)")
    ax[1].loglog(p, p, color="gray", lw=0.6)
    ax[1].set_ylim(1e-30, 1)
    ax[1].set_xlabel("p = sin²θ")
    ax[1].set_ylabel("p_L")
    ax[1].set_title("(b) 相干 X 错误：幂律 p^((d+1)/2)")
    ax[1].legend(fontsize=6.5)
    ml = e3["matched_lambda"]
    ls = sorted(ml, key=float)
    xs = np.arange(len(ls))
    ax[2].bar(xs - 0.2, [ml[k]["p_L3"] for k in ls], 0.4, label="d=3")
    ax[2].bar(xs + 0.2, [ml[k]["p_L5"] for k in ls], 0.4, label="d=5")
    ax[2].set_yscale("log")
    ax[2].set_xticks(xs)
    ax[2].set_xticklabels([f"Λ={float(k):g}\np={ml[k]['p']:.3f}" for k in ls])
    ax[2].set_ylabel("每轮逻辑错误 (X 型表面码)")
    ax[2].set_title("(c) 匹配 Λ(3→5)：1.40 / 2.14 / 4 / 12")
    ax[2].legend()
    fig.tight_layout()
    save(fig, "fig_e3")


def fig_e4():
    e4 = J("e4_longrun.json")
    fig, ax = plt.subplots(2, 3, figsize=(11.5, 6.4))
    # (a) static error layer: constant logical channel, exact P^T up to 1e9
    st = e4["static"]
    for (L, r), c in zip(sorted(st.items(), key=lambda kv: int(kv[0])), C):
        ax[0, 0].semilogx(r["Ts"], r["fid_T"], color=c, label=f"L={L} (p_L={r['p_L']:.1e})")
    ax[0, 0].axhline(0.5, color="gray", ls=":", lw=0.8)
    ax[0, 0].set_xlabel("QEC 周期数 T")
    ax[0, 0].set_ylabel("逻辑保真度（初态 (1,1,1)/√3）")
    ax[0, 0].set_title("(a) 静态相干错误：P^T 精确复合")
    ax[0, 0].legend(fontsize=7)
    # (b) varying errors: logical vs bare per-cycle epsilon_Z
    vr = e4.get("varying")
    if vr:
        for (L, r), c in zip(sorted(vr["surface3"].items(), key=lambda kv: int(kv[0])), C):
            rows = [x for x in r["rows"] if x["T"] >= 10]
            lg = list(__import__("itertools").takewhile(lambda x: x["Mzz"] > 0.4, rows))
            bg = list(__import__("itertools").takewhile(lambda x: x["bare_Mzz"] > 0.4, rows))
            ax[0, 1].loglog([x["T"] for x in lg], [x["eps_Z"] for x in lg], "-", color=c, label=f"逻辑 L={L}")
            ax[0, 1].loglog([x["T"] for x in bg], [x["bare_eps_Z"] for x in bg], "--", color=c,
                            label=f"裸比特 L={L}")
        ax[0, 1].set_xlabel("周期数 T")
        ax[0, 1].set_ylabel("每周期 Z 错误 ε_Z")
        ax[0, 1].set_title("(b) 周期间变化误差：逻辑 vs 裸比特 (仅 Mzz>0.4)")
        ax[0, 1].legend(fontsize=6.5, ncol=2)
        # (c) repetition code distance scan at T = 1e4
        for L, c in zip(("8", "16", "32"), C):
            ds, ev = [], []
            for d, v in sorted(vr["rep"][L].items(), key=lambda kv: int(kv[0])):
                row = [x for x in v["rows"] if x["T"] == 10000][0]
                ds.append(int(d))
                ev.append(max(row["eps_Z"], 1e-30))
            ax[0, 2].semilogy(ds, ev, "o-", color=c, label=f"L={L}")
        ax[0, 2].set_xlabel("重复码距离 d")
        ax[0, 2].set_ylabel("每周期 ε_Z (T=10⁴)")
        ax[0, 2].set_title("(c) 距离标度（相干拟随机错误）")
        ax[0, 2].legend()
    # (d) engine long run vs exact Kraus
    el = e4["engine_long"]
    for (key, v), c in zip(sorted(el.items()), [C[i % 10] for i in range(8)]):
        rows = v["rows"]
        ax[1, 0].loglog([r["T"] for r in rows], [max(r["d_bloch_vs_exact"], 1e-17) for r in rows],
                        "o-" if key.startswith("L16") else "s--", ms=3, color=c, label=key)
    ax[1, 0].set_xlabel("周期数 T")
    ax[1, 0].set_ylabel("四元数引擎 vs 精确 Kraus：|ΔBloch|")
    ax[1, 0].set_title("(d) 引擎长时运行：精度决定漂移")
    ax[1, 0].legend(fontsize=6, ncol=2)
    # (e) precision-only stress
    po = e4.get("precision_only")
    if po:
        for dt, c in zip(("fp32", "fp16", "bf16"), C):
            for mode, ls in (("qec", "-"), ("noqec", "--"), ("bare", ":")):
                rows = po[dt][mode]["rows"]
                ax[1, 1].loglog([r["T"] for r in rows], [max(r["dev"], 1e-12) for r in rows], ls, color=c,
                                label=f"{dt} {mode}")
        ax[1, 1].set_xlabel("周期数 T")
        ax[1, 1].set_ylabel("Bloch 偏离初态")
        ax[1, 1].set_title("(e) 纯算术精度压力（无注入错误）")
        ax[1, 1].legend(fontsize=6, ncol=3)
    # (f) circuit-level 17q vs 9q trajectory
    tr = e4["circuit_vs_codecap"]["trace"]
    ax[1, 2].semilogy([r["t"] for r in tr], [max(r["dBloch"], 1e-17) for r in tr], "o-")
    ax[1, 2].set_xlabel("周期")
    ax[1, 2].set_ylabel("|Bloch₁₇ − Bloch₉|")
    ax[1, 2].set_title("(f) 17 比特电路级 vs 9 比特 code-capacity")
    fig.tight_layout()
    save(fig, "fig_e4")


def fig_e5():
    e5 = J("e5_nn.json")
    names = {"quat_polar": ("四元数-极分解 (9 参数)", C[0], "-"), "linear_ls": ("线性最小二乘 (9)", C[2], "--"),
             "quat_iso": ("四元数-各向同性 (4)", C[1], "-"), "gru": ("GRU (13443)", C[3], "-")}
    cases = [("static", L, f"静态 L={L}") for L in ("8", "16", "32")] + \
            [("varying", k, f"非平稳 {k}") for k in sorted(e5.get("varying", {}))]
    n = len(cases)
    fig, ax = plt.subplots(2, 3, figsize=(11.5, 6.2))
    ax = ax.ravel()
    for a, (grp, key, title) in zip(ax, cases[:6]):
        r = e5[grp][key]
        for m, (lab, c, ls) in names.items():
            d = r["errors"].get(m)
            if not d:
                continue
            Ts = sorted(int(t) for t in d)
            a.loglog(Ts, [max(d[str(t)], 1e-17) for t in Ts], ls, color=c, marker="o", ms=2.5, label=lab)
        Ts = sorted(int(t) for t in r["truth_max_abs"])
        a.loglog(Ts, [max(r["truth_max_abs"][str(t)], 1e-17) for t in Ts], "k:", label="真值 Bloch 幅度")
        a.axvline(r["Ttrain"], color="gray", lw=0.8)
        a.set_xlabel("预测周期 T（竖线 = 训练窗口末端）")
        a.set_ylabel("max |Bloch 误差|")
        a.set_title(title)
        a.set_ylim(1e-17, 3)
    ax[0].legend(fontsize=6.5)
    for a in ax[n:]:
        a.axis("off")
    fig.tight_layout()
    save(fig, "fig_e5")


FIGS = {"e1": fig_e1, "e2": fig_e2, "e3": fig_e3, "e4": fig_e4, "e5": fig_e5}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        FIGS[k]()

