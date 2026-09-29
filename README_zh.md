<div align="center">

<h1>Are Near-Tied LLM Rankings Robust to<br>Family-DIF-Guided Benchmark Recomposition?</h1>
<h3>基于残差家族 DIF 与匹配随机对照的、按所有者分离的近平局排名审计</h3>

<p><strong>Poster at NeurIPS 2026 TAE Workshop</strong><br>
<sub>TAE (Trust-AI-Eval): Can We Trust AI Evaluation?</sub></p>

<p>
<a href="https://github.com/qiaoyuan667">Qiaoyuan Zheng</a> · Yiqu Yang<br>
ETH Zurich
</p>

<p>
<a href="https://arxiv.org/abs/2609.00482"><img src="https://img.shields.io/badge/arXiv-2609.00482-b31b1b?style=flat-square" alt="在 arXiv 阅读论文"></a>
<a href="https://qiaoyuan-zheng.com/near-tie-robustness/"><img src="https://img.shields.io/badge/%E9%A1%B9%E7%9B%AE%E4%B8%BB%E9%A1%B5-Website-163d8d?style=flat-square" alt="访问项目主页"></a>
<a href="#快速开始验证已发布结果"><img src="https://img.shields.io/badge/%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B-%E9%AA%8C%E8%AF%81-087f8c?style=flat-square" alt="验证已发布结果"></a>
<a href="#审计你自己的基准"><img src="https://img.shields.io/badge/%E5%AE%A1%E8%AE%A1-%E4%BD%A0%E7%9A%84%E5%9F%BA%E5%87%86-f08c00?style=flat-square" alt="审计你自己的基准"></a>
<a href="https://github.com/qiaoyuan667/near-tie-robustness/actions/workflows/verify.yml"><img src="https://img.shields.io/github/actions/workflow/status/qiaoyuan667/near-tie-robustness/verify.yml?branch=main&style=flat-square&label=verify" alt="产物验证状态"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-5865f2?style=flat-square" alt="代码许可：MIT"></a>
</p>

<p><a href="README.md">English</a> · <strong>简体中文</strong></p>

</div>

## 排行榜上不到一个百分点的差距，足以说明一个模型更好吗？

排行榜上的语言模型常常只相差不到一个百分点。只有当这个排序不依赖于*恰好纳入了哪些*基准题目时，这样的差距才有意义。**本仓库检验的正是这个假设：**
当把基准重组为“难度不随模型家族而变”的题目时，近平局的排序是否依然成立？与同样长度的随机子测验相比，排序变化是否更多？

| 基准 | 题目 | 模型家族 | 匹配随机对照 |
| :---: | :---: | :---: | :---: |
| **5** | **43,144** | **5** | **每个基准 1,000 次** |

**[项目主页](https://qiaoyuan-zheng.com/near-tie-robustness/) · [论文](https://arxiv.org/abs/2609.00482) · [主要结果](#主要结果) · [快速开始](#快速开始验证已发布结果) · [审计你的基准](#审计你自己的基准) · [复现论文](docs/REPRODUCE.md) · [论文与产物对照](docs/PAPER_ARTIFACT_MAP.md) · [引用](#引用)**

> **动态 · 2026 年 9 月：** 论文已被 NeurIPS 2026 TAE (Trust-AI-Eval) Workshop 接收为 Poster。
> 代码、冻结的参考结果和可复现性记录已以作者署名公开。

## 核心思路

[![三栏示意图。A：在固定不使用家族标签的谱方法 MIRT 项的条件下，从作答矩阵估计残差家族 DIF。B：把完整基准重组为规模相同、按题目组和难易度平衡的低 DIF 子测验与匹配随机子测验。C：在低 DIF 计分下，近平局的跨家族模型对可能发生反转，其他模型对则保持不变。](assets/figures/overview.png)](assets/figures/overview.pdf)

*审计流程概览。C 栏中的模型字母和分数仅作说明，并非实验结果。[矢量 PDF](assets/figures/overview.pdf)。*

1. **估计残差家族 DIF。** 用一个不使用家族标签的谱方法近似多维项目反应理论（MIRT），吸收多维能力结构。剩余的“题目 × 家族”效应度量了 Qwen、Llama、Gemma、Mistral/Mixtral 和 Phi 之间的残差差异项目功能（DIF）。
2. **无泄漏地重组基准。** 在按所有者（owner）分离的折中，一半所有者用于挑选低 DIF 锚题，冻结后的权重再用于给另一半的模型计分。权重使每个“题目组 × 难易度”单元恢复原有的总权重，因此基准的蓝图保持不变。
3. **与匹配基线比较近平局排序。** 对初始分差不超过一个百分点的跨家族模型对，统计低 DIF 计分下的严格排序反转，并与 1,000 个长度和构成相同、但不考虑 DIF 的随机子测验比较。相对其中位数的*超额*反转率，把针对性的构成敏感性与普通的子抽样噪声区分开来。

残差 DIF 只是一种诊断指标：它不能证明不公平或因果性的家族机制，低 DIF 分数也不是被提议用来替代原分数的“更正确”的分数。

## 主要结果

*以下数字来自 [arXiv:2609.00482](https://arxiv.org/abs/2609.00482)，可由 [`results/`](results) 中冻结的结果表复现；这不是实时排行榜。*

### 整体排名稳定，但近平局并不稳定

| 基准 | $K$ | Kendall $\tau_b$ | 近平局对数 | 低 DIF 反转率 | 匹配随机 | 超额（百分点） | $p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU-Pro | 64/32 | .924 | 308 | 47.1% | 18.5% | **+28.6** | .001 |
| BBH | 128/128 | .915 | 2,226 | 42.1% | 25.2% | **+16.9** | .001 |
| MMLU | 128/128 | .930 | 3,235 | 40.7% | 16.3% | **+24.4** | .001 |
| HellaSwag | 16/64 | .948 | 4,533 | 30.9% | 11.4% | **+19.5** | .001 |
| WinoGrande | 8/8 | .900 | 5,574 | 33.8% | 34.7% | −0.9 | .689 |

- **整体排名几乎不变：** 全基准排名与低 DIF 排名高度相关（$\tau_b$ = .900–.948），所有跨家族比较中只有 2.5–4.2% 发生反转。
- **近平局会翻转：** 在五个基准中的四个里，初始分差在一个百分点以内的跨家族模型对有 30.9–47.1% 发生反转，比匹配随机子测验高出 16.9–28.6 个百分点（均为 $p$ = .001）。
- **一个无效应的基准：** WinoGrande 没有可靠的超额反转（−0.9 个百分点，$p$ = .689）。

### 在更宽的分差范围内超额反转依然存在

[![五个基准在 0.25 至 5 个百分点的全基准分差阈值下的超额近平局反转率。](assets/figures/gap-excess.png)](figures/gap_excess_verified.pdf)

*论文图 1。[矢量 PDF](figures/gap_excess_verified.pdf) · [源数据表](results/gap_sensitivity/gap_sensitivity_summary.csv)。*

在五个百分点的分差阈值下，四个主分析为正的基准仍比匹配随机对照高出 5.2–19.1 个百分点；WinoGrande 在所有阈值下均无显著超额。预先设定的一个百分点以外的阈值属于描述性的敏感性分析。

### 结论对总体设定的扰动稳健

[![每个基准在基线设定和九种总体扰动下的超额反转率。](assets/figures/population-robustness.png)](figures/population_robustness_verified.pdf)

*论文图 2。[矢量 PDF](figures/population_robustness_verified.pdf) · [源数据表](results/population_robustness/robustness_summary.csv)。*

在不同的所有者上限、不依赖分数的检查点选择、保守的谱系过滤以及五种“去掉一个家族”的分析中，MMLU-Pro、BBH、MMLU 和 HellaSwag 始终呈现正的超额反转，且匹配随机 $p \le .05$。每个家族的平均分数变化方向都至少在一个基准上发生改变。**没有任何家族具有一致的优势。**

### 题目特征可复现，但没有得到确证的语义解释

[![两位盲法标注者在十个内容维度上，稳定高 DIF 题目与匹配对照题目之间的配对患病率差异。](assets/figures/content-audit.png)](figures/content_audit_verified.pdf)

*论文图 3（附录）。[矢量 PDF](figures/content_audit_verified.pdf) · [源数据表](results/content_audit/paired_binary_enrichment.csv)。*

在每个基准上，残差“题目–家族”特征都能在互不重叠的两半所有者之间复现：家族层面相关系数的中位数为 $\rho$ = .308–.589，前 20% 题目的重叠率为 31.5–38.5%（独立基线为 20%）。对 250 组匹配题目对进行的盲法内容审计一致性良好（$\kappa$ = .715），但没有任何内容维度满足预先设定的双标注者确证标准。

## 快速开始：验证已发布结果

这一流程无需下载基准数据，也不调用任何模型。它会运行测试、从已发布的重复样本重新汇总统计量、从冻结的结果表重新生成结果图，并用随附的校验和核对每个公开文件。

```bash
git clone https://github.com/qiaoyuan667/near-tie-robustness.git
cd near-tie-robustness
python3.12 -m venv .venv
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python -m pip install -r requirements-pinned.txt
python -m pip install -e . --no-deps
python -m pytest -q -p no:cacheprovider
python tools/render_paper_figures.py --output-dir outputs/paper_figures
python tools/audit_release.py
```

- **Python 3.12** 是经过验证的环境（3.12.14）。包本身声明支持 3.10+，但并非每个固定版本的依赖都为所有 Python 版本提供 wheel。请保持固定的数值计算依赖：精确平局的计数对浮点库的变化很敏感。
- **部分测试被跳过是正常的：** 未安装 PyTorch 时会跳过 PyTorch 测试，它们使用单独的 [direct-MIRT 环境](docs/REPRODUCE.md#direct-logistic-mirt-comparison)。
- **`make verify`** 会运行测试和只读的发布审计。
- **已安装命令的冒烟测试**（合成数据上的维护者流程、Python API、内容统计重放、图表生成；每次请使用新目录）：

  ```bash
  python tools/smoke_check.py --output-dir ../command-check
  ```

在 Windows 上，请用 `.venv\Scripts\activate` 激活环境，并使用 `set PYTHONDONTWRITEBYTECODE=1`。原生 Windows 环境尚未经过验证。

## 审计你自己的基准

准备一个完整的二值“题目 × 模型”作答矩阵，以及模型 ID、家族、所有者和题目组信息：可以是单个 NPZ 文件，也可以是 NPY 矩阵加上对齐的元数据 CSV 文件。先用合成数据试用接口：

```bash
python examples/make_synthetic_benchmark.py --output ../audit-demo.npz
family-dif-audit ../audit-demo.npz --quick --output ../audit-demo-output
```

然后用论文的主设定分析你的数据：

```bash
family-dif-audit ../benchmark.npz --output ../benchmark-audit
```

`report.md` 和 `summary.json` 会报告所选的 $K$、符合条件的模型对数、反转率、匹配随机中位数、超额百分点以及经验 $p$ 值。`--quick`（K ≤ 32，199 个对照）只用于检查接口，不是论文配置。不显著的结果并不能证明排序在一般意义上稳健。
**[维护者指南 →](docs/MAINTAINER_GUIDE.md)**（英文）输入格式、样本量检查、平局处理、参数设置和 Python API。

## 从题目级作答数据复现论文

原始输入是随 [RouterEval](https://huggingface.co/datasets/linggm/RouterEval) 发布的题目级作答矩阵，以及 [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) 测试集的元数据。它们会被下载到代码目录之外，并校验哈希（下载约 88 MB；仅全局矩阵就约 1.7 GB）：

```bash
python tools/prepare_inputs.py --data-root ../audit-data --download
python tools/reproduce.py --data-root ../audit-data --stage all
```

`all` 会运行谱方法主流程、附加诊断、离线内容标签重放和图表渲染。直接 logistic-MIRT 对比使用单独的环境。完整重跑属于研究级别的计算量。
**[复现指南 →](docs/REPRODUCE.md)**（英文）分阶段命令、预期输出和数值检查。

内容审计的统计量可以仅凭已发布的数值标签重新计算，不需要题目文本或任何模型 API：

```bash
family-dif-content-replay replay \
  --labels results/content_audit/labels.csv \
  --reference-dir results/content_audit \
  --output-dir outputs/content_audit_replay
```

## 文档与可复现性

以下文档均为英文。

| 我想…… | 从这里开始 |
| --- | --- |
| 找到论文中某个结论对应的代码和数据表 | [论文与产物对照](docs/PAPER_ARTIFACT_MAP.md) |
| 查看所有已发布数字，包括后续诊断 | [已发布结果](docs/RESULTS.md) · [诊断分析](docs/DIAGNOSTICS.md) |
| 获取、对齐并校验上游数据 | [数据指南](docs/DATA.md) |
| 分阶段重跑完整分析 | [复现指南](docs/REPRODUCE.md) |
| 审计我维护的基准 | [维护者指南](docs/MAINTAINER_GUIDE.md) |
| 查看盲法内容审计及标注细则 | [内容审计指南](docs/CONTENT_AUDIT.md) |
| 重新生成或复用图表 | [图表来源说明](docs/FIGURES.md) |
| 预览或更新项目主页 | [主页维护说明](docs/WEBSITE.md) |
| 了解实际重跑和验证过哪些内容 | [验证记录](provenance/REPRODUCIBILITY_CHECK.md) |
| 报告问题或分享复现发现 | [GitHub issues](https://github.com/qiaoyuan667/near-tie-robustness/issues) |

仓库不重新分发原始基准文本、原始模型标识符、作答矩阵、标注理由、服务商日志或任何凭据。为支持统计重放，仓库包含匿名的数值标注标签以及汇总后的随机对照和 bootstrap 重复样本。
仓库目录结构见[英文 README](README.md#documentation-and-reproducibility)。

## 适用范围与局限

- **观察性的家族划分。** 家族标签由模型标识符推断，可能混杂了架构、训练数据和上传者习惯。按所有者分离的设计和总体扰动可以减少特定偏差，但无法识别因果性的家族机制。
- **五个静态基准。** 它们以封闭式题目为主，且来自同一个作答数据集合；MMLU 与 MMLU-Pro 同源，不是相互独立的重复验证。
- **条件性的残差。** 谱方法 MIRT 近似是线性的，残差效应中仍可能包含非线性或未被测量的能力差异。一个百分点的阈值是操作性定义，DIF 也不意味着不公平。

## 许可

- **代码、文档、图表和已发布的结果文件：** [MIT](LICENSE)，以作者对这些材料享有的权利为限。
- **第三方材料：** 依赖库、基准数据集和题目文本仍适用其上游许可和条款。本许可不会对 RouterEval、MMLU-Pro 或其他基准内容重新授权；详见[数据指南](docs/DATA.md)。

Copyright (c) 2026 Qiaoyuan Zheng and Yiqu Yang.

## 引用

如果使用了本仓库的代码或已发布的结果，请引用：

```bibtex
@article{zheng2026near,
  title={Are Near-Tied LLM Rankings Robust to Family-DIF-Guided Benchmark Recomposition?},
  author={Zheng, Qiaoyuan and Yang, Yiqu},
  journal={arXiv preprint arXiv:2609.00482},
  year={2026}
}
```
