# quat-qec-sim

**中文** | [English](#english)

用**四元数 + 标准浮点张量**在单机上模拟多量子比特态矢，并检验量子纠错（QEC）与“量子优势类”算法的**结构一致性**。全程**无外部噪声**：没有随机数、没有噪声注入、没有复数 dtype——全部偏差都是浮点位宽或显式给定的确定性相干（SU(2)）误差。

- 📄 报告（25 页，中文，TeX 源码在 [`report/`](report/)）：[`report/report.pdf`](report/report.pdf)
- 🧪 全部实验的原始数据、日志与图：[`results/`](results/)
- 🔁 欢迎复现、挑错、提 issue——见下方「如何验证」。

## 核心思想

单比特振幅 $(a,b)\in\mathbb{C}^2$ 编码为实四元数 $s=(\mathrm{Re}\,a,\,-\mathrm{Im}\,b,\,\mathrm{Re}\,b,\,-\mathrm{Im}\,a)$，酉门 $u\in SU(2)$ 的作用变为 Hamilton 乘积 $s'=u*s$。多比特态是形状 `(2,)*n + (2,)` 的**实**张量；受控门只在控制位为 1 的子空间上做同样的四元数乘法。`dtype`、`gate_bits`（门量化位宽）、`renorm_gate` 是仅有的误差旋钮。

## 主要结果（均为单机实测）

| 主题 | 结果 |
|---|---|
| 引擎正确性（n ≤ 18） | 与独立 complex128 参考最大振幅差 ≤ 1.3e-15，范数漂移 ≤ 8e-15 |
| Grover（n = 22） | 与理论 sin²((2k+1)θ) 最大差 1.3e-11 |
| Shor（N = 15…143，至 24 比特） | 周期/因子分布与理论、FFT 参考的 TV 距离 ≤ 2.5e-15 |
| d = 3 码（Steane、五比特、Shor-9、surface3） | 相干误差下 p_L ∝ p^2.00（斜率 1.997–2.000） |
| 重复码 d 至 21 | 幂律 p^((d+1)/2) 被精确复现 |
| 电路级 17 比特表面码 | 一周期逻辑通道与稠密理论偏差 ≤ 2.1e-15 |
| 长时（静态误差层） | 逻辑通道 P^T 精确外推到 10^9 周期；逐周期全态矢轨迹 2×10^4 周期后 fp64 偏差 ~1e-11、fp32 ~1e-5，fp16/bf16 1000 周期内 Bloch 偏差 0.07–0.69 |
| 四元数神经代理（9 参数） | 静态层外推 T ≤ 16384 误差 ≤ 8e-9；但同为 9 参数的闭式最小二乘更精确，非平稳误差下所有时不变代理误差均为 O(0.04–0.1) |
| fp64 引擎规模上限 | n = 26（16 GB 显存） |

## ⚠️ 结论边界（请务必一并阅读）

- 这是**结构一致性**检验，**不是**对任何硬件实验数值的复现：无噪声仿真不能给出硬件的随机逻辑错误率。
- 表面码的 Λ₃→₅ = 1.40 / 2.14 / 4 / 12 是把 p_phys **调参**到对应值得到的，**不是预测**；模型独立的输出是重复码 Λ₃→₅·p_phys ≈ 0.34。
- 重复码在 d ≥ 5 的偏离**尚未诊断**。
- 算法层只验证**输出**与理论一致，**不验证量子加速**；仿真代价为 2^n。
- 报告第 3 节引用的外部实验数据：16 个 arXiv 编号均已核实存在，表中主要数值已对照摘要或全文逐条核对；厂商的“经典需要 10^25 年”类陈述属外推而非测量，报告中已分类标注（[P] 一手 / [S] 二手）。

## 目录

```
qsv.py            四元数浮点态矢引擎 QuatSV 与 complex128 参考 RefSV
quat_prims.py     四元数原语（quat_mul / quat_exp / 并行与顺序扫描），独立实现
algos.py          E2：Grover / DJ / BV / QFT / Shor / GHZ / 随机电路 / OTOC
qec.py            稳定子码、确定性相干误差模型、译码器、精确逻辑通道
qec_fast.py       qec.py 的快速逻辑通道实现
exp_e1.py         E1：引擎认证、精度阶梯、吞吐
exp_qec1.py       E3：code-capacity 扫描
exp_qec2.py       E4：电路级、静态/变化误差长时、引擎长时、精度压力
exp_nn.py         E5：四元数神经代理 vs GRU
make_figs.py      作图
tests/            单元测试
results/          JSON 数据、日志、图
report/           TeX 源码与 PDF
```

## 如何验证

环境：Python ≥ 3.10，`pip install -r requirements.txt`。有 CUDA 时自动使用 GPU，否则退回 CPU（大 n 与 E4/E5 会慢很多）。

```bash
python -m unittest discover tests -v     # 一致性测试（5 通过，1 项可选外部参照在缺失时跳过）
python exp_e1.py                         # E1 → results/e1_engine.json
python algos.py [grover dj shor ghz rcs otoc]   # E2
python exp_qec1.py                       # E3
python -u exp_qec2.py [circuit static varying engine_long precision]   # E4
python -u exp_nn.py [static varying]     # E5
python make_figs.py [e1..e5]             # results/fig/
cd report && tectonic -X compile report.tex   # 重新编译报告（需要 CJK 字体）
```

参考机器：RTX 4070 Ti SUPER (16 GB)、i7-14650HX、31.6 GB 内存、Python 3.10.11、numpy 2.2.6、torch 2.5.1+cu121。E2 约 8 min、E3 约 4.5 min；E4 与 E5 的 `varying` 更久（单次 GRU 训练最长约 10 min）。注意：`results/` 中多数 `*.txt` 控制台日志由 PowerShell 重定向产生，编码为 **UTF-16LE**（GitHub 会显示为二进制），可用 `python -c "print(open('results/e2_log.txt', encoding='utf-16').read())"` 查看；JSON 与 `e5_log.txt` 为 UTF-8。

**发布前已做的独立复跑**：在干净副本中重跑 `python -u exp_nn.py static`，`e5_nn.json` 静态部分 492 个数值中 476 个与已发表结果**逐比特相同**（含 CUDA 上训练的 GRU），其余 16 个均为墙钟耗时字段。所有实验没有随机数发生器输入（门序列取自 Weyl/黄金比例低差异序列，训练种子固定）。若你在其他硬件上得到不同的数值，请开 issue 并附上环境信息——这正是本仓库想收集的反馈。

### 可选的外部交叉核对

`exp_e1.py` 与 `tests/test_qsv.py` 在能导入名为 `exact_reference`（提供 `ExactStateVectorSim`）的外部精确模拟器时会多做一项交叉核对；本仓库**不含**该模拟器，缺失时自动跳过。`results/e1_engine.json` 中的 `local_cross` 键记录了作者当时用一个未公开精确模拟器得到的 2.5–8e-15，**他人无法复现，不计入可独立验证的结论**；可独立验证的参照是 complex128。

## 脱敏说明

已移除本地路径、未公开项目的名称与代码依赖、私有仓库信息；原先依赖未公开代码的四元数原语已在 `quat_prims.py` 中按教科书四元数代数重新实现（并行扫描与顺序扫描最大差 1.4e-15，由测试检验）。报告第 2 节保留了作者自己公开仓库的可信度分级，其余未公开项目只以一行概括。

## 许可

- 代码：[MIT](LICENSE)
- 报告（`report/`）与图（`results/fig/`）：[CC BY 4.0](LICENSE-REPORT.md)

## 引用

见 [`CITATION.cff`](CITATION.cff)。

---

## English

A single-machine study that simulates multi-qubit state vectors using **quaternions on standard floating-point tensors** and tests the **structural consistency** of quantum error correction (QEC) and "quantum-advantage-type" algorithms. **No external noise is used**: no RNG, no noise injection, no complex dtype. Every deviation is either floating-point precision or an explicitly specified deterministic coherent SU(2) error.

- 📄 Report (25 pages, **in Chinese**; TeX sources in [`report/`](report/)): [`report/report.pdf`](report/report.pdf)
- 🧪 Raw data, logs and figures of every experiment: [`results/`](results/)
- 🔁 Please reproduce, challenge and file issues — see *How to verify* below.

### Idea

A single-qubit amplitude pair `(a, b)` is encoded as a real quaternion `s = (Re a, −Im b, Re b, −Im a)`; a unitary `u ∈ SU(2)` acts as the Hamilton product `s' = u * s`. An n-qubit state is a **real** tensor of shape `(2,)*n + (2,)`; controlled gates apply the same quaternion product on the control-1 subspace. `dtype`, `gate_bits` (gate quantisation) and `renorm_gate` are the only error knobs.

### Headline results (measured on one machine)

| Topic | Result |
|---|---|
| Engine correctness (n ≤ 18) | max amplitude error vs. independent complex128 reference ≤ 1.3e-15; norm drift ≤ 8e-15 |
| Grover (n = 22) | max deviation from sin²((2k+1)θ): 1.3e-11 |
| Shor (N = 15…143, up to 24 qubits) | TV distance to theory / FFT reference ≤ 2.5e-15 |
| d = 3 codes (Steane, 5-qubit, Shor-9, surface3) | p_L ∝ p^2.00 under coherent errors (slopes 1.997–2.000) |
| Repetition code up to d = 21 | power law p^((d+1)/2) reproduced exactly |
| Circuit-level 17-qubit surface code | one-cycle logical channel matches dense theory to ≤ 2.1e-15 |
| Long runs (static-error layer) | logical channel P^T extrapolated exactly to 10^9 cycles; full-state trajectory after 2×10^4 cycles: fp64 ~1e-11, fp32 ~1e-5; fp16/bf16 reach 0.07–0.69 Bloch error within 1000 cycles |
| Quaternion neural surrogate (9 params) | static-layer extrapolation to T ≤ 16384 with error ≤ 8e-9; a closed-form least-squares fit with the same 9 parameters is more accurate, and for non-stationary errors every time-invariant surrogate has O(0.04–0.1) error |
| fp64 engine size limit | n = 26 (16 GB VRAM) |

### ⚠️ Limits — please read

- This is a **structural-consistency** check, **not** a reproduction of any hardware experiment's numbers: a noiseless simulation cannot yield hardware's stochastic logical error rates.
- The surface-code Λ₃→₅ = 1.40 / 2.14 / 4 / 12 values are obtained by **tuning** p_phys to match; they are **not predictions**. The model-independent output is the repetition-code Λ₃→₅·p_phys ≈ 0.34.
- The repetition-code deviation at d ≥ 5 is **undiagnosed**.
- Algorithms are checked for correct **output** only; **no quantum speed-up** is shown (simulation costs 2^n).
- External data in Section 3 of the report: all 16 cited arXiv IDs were verified to exist and the main tabulated numbers were checked against abstracts or full texts. Vendor "classical would need 10^25 years" statements are extrapolations, not measurements, and are labelled as such ([P] primary / [S] secondary).

### How to verify

Requirements: Python ≥ 3.10, `pip install -r requirements.txt`. CUDA is used if available, otherwise CPU (much slower for large n and for E4/E5).

```bash
python -m unittest discover tests -v     # 5 pass, 1 optional external-reference test skipped when absent
python exp_e1.py                         # E1 -> results/e1_engine.json
python algos.py [grover dj shor ghz rcs otoc]   # E2
python exp_qec1.py                       # E3
python -u exp_qec2.py [circuit static varying engine_long precision]   # E4
python -u exp_nn.py [static varying]     # E5
python make_figs.py [e1..e5]             # results/fig/
cd report && tectonic -X compile report.tex   # rebuild the report (needs CJK fonts)
```

Reference machine: RTX 4070 Ti SUPER (16 GB), i7-14650HX, 31.6 GB RAM, Python 3.10.11, numpy 2.2.6, torch 2.5.1+cu121. E2 takes ~8 min, E3 ~4.5 min; E4 and E5 `varying` take longer (a single GRU fit up to ~10 min). Note: most `results/*.txt` console logs were produced by PowerShell redirection and are **UTF-16LE** (GitHub shows them as binary); read them with `python -c "print(open('results/e2_log.txt', encoding='utf-16').read())"`. The JSON files and `e5_log.txt` are UTF-8.

**Independent re-run before release:** `python -u exp_nn.py static` was re-run in a clean copy; 476 of the 492 numeric values of the static part of `e5_nn.json` are **bit-identical** to the published ones (including the GRU trained on CUDA), and the other 16 are wall-clock timing fields. No experiment takes any RNG input. If you get different numbers on other hardware, please open an issue with your environment — that is exactly the feedback this repository is meant to collect.

**Optional external cross-check.** `exp_e1.py` and `tests/test_qsv.py` perform one extra cross-check if an external exact simulator importable as `exact_reference` (providing `ExactStateVectorSim`) is present; it is **not** included here and the check is skipped when absent. The `local_cross` key in `results/e1_engine.json` (2.5–8e-15) comes from an unpublished simulator of the author and **cannot be reproduced by others**; it is not counted among independently verifiable claims. The independently verifiable reference is complex128.

### Desensitisation

Local paths, names and code dependencies of unpublished projects and private-repository details were removed. The quaternion primitives that used to come from unpublished code were re-implemented from textbook quaternion algebra in `quat_prims.py` (parallel vs. sequential scan max difference 1.4e-15, checked by a test).

### License

- Code: [MIT](LICENSE)
- Report (`report/`) and figures (`results/fig/`): [CC BY 4.0](LICENSE-REPORT.md)

### Citation

See [`CITATION.cff`](CITATION.cff).
