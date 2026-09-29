<div align="center">

<h1>Are Near-Tied LLM Rankings Robust to<br>Family-DIF-Guided Benchmark Recomposition?</h1>
<h3>An owner-disjoint audit of near-tied leaderboard orderings with residual family DIF and matched-random controls</h3>

<p><strong>Poster at NeurIPS 2026 TAE Workshop</strong><br>
<sub>TAE (Trust-AI-Eval): Can We Trust AI Evaluation?</sub></p>

<p>
<a href="https://github.com/qiaoyuan667">Qiaoyuan Zheng</a> · Yiqu Yang<br>
ETH Zurich
</p>

<p>
<a href="https://arxiv.org/abs/2609.00482"><img src="https://img.shields.io/badge/arXiv-2609.00482-b31b1b?style=flat-square" alt="Read the paper on arXiv"></a>
<a href="https://qiaoyuan-zheng.com/near-tie-robustness/"><img src="https://img.shields.io/badge/Project-Website-163d8d?style=flat-square" alt="Visit the project website"></a>
<a href="#quick-start-verify-the-released-results"><img src="https://img.shields.io/badge/Quick_Start-Verify-087f8c?style=flat-square" alt="Verify the released results"></a>
<a href="#audit-your-own-benchmark"><img src="https://img.shields.io/badge/Audit-Your_Benchmark-f08c00?style=flat-square" alt="Audit your own benchmark"></a>
<a href="https://github.com/qiaoyuan667/near-tie-robustness/actions/workflows/verify.yml"><img src="https://img.shields.io/github/actions/workflow/status/qiaoyuan667/near-tie-robustness/verify.yml?branch=main&style=flat-square&label=verify" alt="Artifact verification status"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-5865f2?style=flat-square" alt="Code license: MIT"></a>
</p>

<p><strong>English</strong> · <a href="README_zh.md">简体中文</a></p>

</div>

## Is a sub-one-point leaderboard gap enough to call one model better?

Leaderboards often separate language models by less than one percentage point.
Such a gap is only meaningful if the implied ordering does not depend on
*which* benchmark items happen to be included. **This repository audits that
assumption:** does a near-tied ordering survive when the benchmark is
recomposed toward items whose difficulty does not depend on the model family,
beyond what an equally short random subtest would do?

| Benchmarks | Items | Model families | Matched-random controls |
| :---: | :---: | :---: | :---: |
| **5** | **43,144** | **5** | **1,000 per benchmark** |

**[Project website](https://qiaoyuan-zheng.com/near-tie-robustness/) · [Paper](https://arxiv.org/abs/2609.00482) · [Key results](#key-results) · [Quick start](#quick-start-verify-the-released-results) · [Audit your benchmark](#audit-your-own-benchmark) · [Reproduce the paper](docs/REPRODUCE.md) · [Paper-to-artifact map](docs/PAPER_ARTIFACT_MAP.md) · [Citation](#citation)**

> **News · September 2026:** The paper was accepted as a poster at the NeurIPS
> 2026 TAE (Trust-AI-Eval) Workshop. The code, frozen reference results, and
> reproducibility records are public under the authors' names.

## The idea at a glance

[![Overview in three panels. A: residual family DIF is estimated from the response matrix with a family-label-free spectral MIRT term held fixed. B: the full benchmark is recomposed into a low-DIF subtest and a matched-random subtest of the same size, balanced by item group and easiness. C: near-tied cross-family pairs can reverse under low-DIF scoring, while other pairs are preserved.](assets/figures/overview.png)](assets/figures/overview.pdf)

*Overview of the audit. Model letters and scores in panel C are illustrative,
not results. [Vector PDF](assets/figures/overview.pdf).*

1. **Estimate residual family DIF.** A family-label-free spectral approximation
   to multidimensional item-response theory (MIRT) absorbs the multidimensional
   ability structure. The remaining item-by-family effects measure residual
   differential item functioning (DIF) across Qwen, Llama, Gemma,
   Mistral/Mixtral, and Phi models.
2. **Recompose the benchmark without leakage.** In owner-disjoint folds, one
   owner half selects low-DIF anchor items. Frozen weights then score models in
   the other half. The weights restore every item-group × easiness cell to its
   original mass, so the benchmark blueprint does not change.
3. **Compare near-tied orderings against a matched baseline.** For
   cross-family pairs within one percentage point, we count strict rank
   reversals under low-DIF scoring. The reversal rate is compared with 1,000
   subtests of the same length and composition that ignore DIF. The *excess*
   over their median isolates targeted composition sensitivity from ordinary
   subsampling noise.

Residual DIF is a diagnostic. It does not establish unfairness or a causal
family mechanism, and the low-DIF score is not proposed as a more correct
replacement score.

## Key results

*The numbers below are from [arXiv:2609.00482](https://arxiv.org/abs/2609.00482)
and are reproduced from the frozen tables in [`results/`](results). This is not
a live leaderboard.*

### Global rankings are stable, but near ties are not

| Benchmark | $K$ | Kendall $\tau_b$ | Close pairs | Low-DIF reversals | Matched random | Excess (pp) | $p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU-Pro | 64/32 | .924 | 308 | 47.1% | 18.5% | **+28.6** | .001 |
| BBH | 128/128 | .915 | 2,226 | 42.1% | 25.2% | **+16.9** | .001 |
| MMLU | 128/128 | .930 | 3,235 | 40.7% | 16.3% | **+24.4** | .001 |
| HellaSwag | 16/64 | .948 | 4,533 | 30.9% | 11.4% | **+19.5** | .001 |
| WinoGrande | 8/8 | .900 | 5,574 | 33.8% | 34.7% | −0.9 | .689 |

- **Aggregate rankings barely move:** full-benchmark and low-DIF rankings stay
  strongly correlated ($\tau_b$ = .900–.948), and only 2.5–4.2% of all
  cross-family comparisons reverse.
- **Near ties do move:** in four of five benchmarks, 30.9–47.1% of cross-family
  pairs initially within one point reverse order. This exceeds matched-random
  subtests by 16.9–28.6 percentage points (all $p$ = .001).
- **A null benchmark:** WinoGrande shows no reliable excess (−0.9 points,
  $p$ = .689).

### Excess reversals persist across wider score bands

[![Excess near-tie reversals across full-score gap thresholds from 0.25 to 5 percentage points for five benchmarks.](assets/figures/gap-excess.png)](figures/gap_excess_verified.pdf)

*Paper Figure 1. [Vector PDF](figures/gap_excess_verified.pdf) · [Source table](results/gap_sensitivity/gap_sensitivity_summary.csv).*

At a five-point gap, the four primary-positive benchmarks still exceed
matched-random controls by 5.2–19.1 points. WinoGrande shows no significant
excess at any tested threshold. Thresholds other than the pre-specified one
point are descriptive sensitivity analyses.

### The effect survives population perturbations

[![Excess reversal under the baseline and nine population perturbations for each benchmark.](assets/figures/population-robustness.png)](figures/population_robustness_verified.pdf)

*Paper Figure 2. [Vector PDF](figures/population_robustness_verified.pdf) · [Source table](results/population_robustness/robustness_summary.csv).*

Across owner caps, score-blind checkpoint selection, conservative lineage
filtering, and five leave-one-family-out analyses, MMLU-Pro, BBH, MMLU, and
HellaSwag consistently show positive excess with matched-random $p \le .05$.
Every family changes the direction of its mean score shift at least once across
benchmarks. **No family has a consistent advantage.**

### Item signatures replicate, but no semantic explanation is confirmed

[![Paired prevalence differences between stable high-DIF items and matched controls on ten content axes, for two blinded annotators.](assets/figures/content-audit.png)](figures/content_audit_verified.pdf)

*Paper Figure 3 (appendix). [Vector PDF](figures/content_audit_verified.pdf) · [Source table](results/content_audit/paired_binary_enrichment.csv).*

Residual item–family signatures replicate across disjoint owner halves on every
benchmark. The median family-wise correlation is $\rho$ = .308–.589, and top-20%
overlap is 31.5–38.5% against a 20% independence baseline. A blinded content
audit of 250 matched pairs has good agreement ($\kappa$ = .715). However, no
content axis passes the pre-specified dual-annotator confirmatory criteria.

## Quick start: verify the released results

This path needs no benchmark download or model calls. It runs the tests,
recomputes pooled statistics from the released replicates, regenerates the
result figures from the frozen tables, and checks every public file against the
shipped checksums.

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

- **Python 3.12** is the verified environment (3.12.14). The package declares
  3.10+, but not every pinned wheel exists for every Python release. Keep the
  pinned numerical stack: exact-tie counts are sensitive to floating-point
  library changes.
- **Skipped tests are expected:** PyTorch tests are skipped without PyTorch.
  They use the separate [direct-MIRT environment](docs/REPRODUCE.md#direct-logistic-mirt-comparison).
- **`make verify`** runs the tests and the read-only release audit.
- **Installed-command smoke test** (synthetic maintainer runs, Python API,
  content replay, figure generation; use a new directory each time):

  ```bash
  python tools/smoke_check.py --output-dir ../command-check
  ```

On Windows, activate with `.venv\Scripts\activate` and use
`set PYTHONDONTWRITEBYTECODE=1`. Native Windows execution has not been verified.

## Audit your own benchmark

Prepare a complete binary item-by-model response matrix with model IDs,
families, owners, and item groups, as one NPZ archive or an NPY matrix with
aligned metadata CSV files. Try the interface on synthetic data first:

```bash
python examples/make_synthetic_benchmark.py --output ../audit-demo.npz
family-dif-audit ../audit-demo.npz --quick --output ../audit-demo-output
```

Then run the paper's primary settings on your data:

```bash
family-dif-audit ../benchmark.npz --output ../benchmark-audit
```

`report.md` and `summary.json` report the selected $K$, eligible pairs,
reversal rates, the matched-random median, the excess in percentage points, and
the empirical $p$-value. `--quick` (K ≤ 32, 199 controls) is an interface check,
not the paper configuration. A nonsignificant result does not certify
robustness in general.
**[Maintainer guide →](docs/MAINTAINER_GUIDE.md)** Input formats, sample-size
checks, tie handling, settings, and the Python API.

## Reproduce the paper from item-level responses

The raw inputs are the item-level response matrices released with
[RouterEval](https://huggingface.co/datasets/linggm/RouterEval) and the
[MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) test metadata.
They are downloaded and checksum-verified into a directory outside the checkout
(about 88 MB of downloads; the global matrix alone is about 1.7 GB):

```bash
python tools/prepare_inputs.py --data-root ../audit-data --download
python tools/reproduce.py --data-root ../audit-data --stage all
```

`all` runs the spectral workflow, the additional diagnostics, offline
content-label replay, and figure rendering. The direct logistic-MIRT comparison
uses its own environment. A complete rerun is a research workload.
**[Reproduction guide →](docs/REPRODUCE.md)** Stage-by-stage commands, expected
outputs, and numerical checks.

The content-audit statistics can be recomputed from the released numeric labels
without question text or any model API:

```bash
family-dif-content-replay replay \
  --labels results/content_audit/labels.csv \
  --reference-dir results/content_audit \
  --output-dir outputs/content_audit_replay
```

## Documentation and reproducibility

| I want to… | Start here |
| --- | --- |
| Find the code and table behind a claim in the paper | [Paper-to-artifact map](docs/PAPER_ARTIFACT_MAP.md) |
| Read all released numbers, including later diagnostics | [Released results](docs/RESULTS.md) · [Diagnostics](docs/DIAGNOSTICS.md) |
| Obtain, align, and verify the upstream data | [Data guide](docs/DATA.md) |
| Rerun the full analysis stage by stage | [Reproduction guide](docs/REPRODUCE.md) |
| Audit a benchmark I maintain | [Maintainer guide](docs/MAINTAINER_GUIDE.md) |
| Inspect the blinded content audit and rubric | [Content-audit guide](docs/CONTENT_AUDIT.md) |
| Regenerate or reuse the figures | [Figure provenance](docs/FIGURES.md) |
| Preview or update the project website | [Website guide](docs/WEBSITE.md) |
| See what was actually re-run and verified | [Verification record](provenance/REPRODUCIBILITY_CHECK.md) |
| Report an issue or a reproducibility finding | [GitHub issues](https://github.com/qiaoyuan667/near-tie-robustness/issues) |

<details>
<summary><strong>Repository layout</strong></summary>

```text
configs/       frozen settings, upstream checksums, annotation rubric and schema
docs/          reproduction, data, diagnostics, content, maintainer, and figure guides
examples/      synthetic maintainer-interface example
site/          project website source (published with GitHub Pages)
figures/       paper figures (vector PDFs) and numerical verification
assets/        README figures: overview (PDF and PNG) and PNG renderings of the results
results/       frozen reference tables and anonymous numeric content labels
  primary/                 five benchmarks, K selection, bootstrap and random controls
  gap_sensitivity/         cumulative score-gap analyses
  population_robustness/   ten population specifications
  item_stability/          owner-half replication and item-group attribution
  direct_mirt/             direct logistic-MIRT comparison
  discrimination/          discrimination/reliability-matched controls
  within_family/           paired family-specificity comparison
  capability_profile/      matching support and all replacement scenarios
  content_audit/           anonymous labels and all reported statistical summaries
src/family_dif_benchmark_audit/
  core/            spectral, residual-DIF, and direct logistic-MIRT estimators
  ranking/         primary scoring, pooling, and exact-common-model comparisons
  robustness/      population and cumulative score-gap sensitivity
  diagnostics/     additional matched-control and family-specificity analyses
  interpretation/  item signatures, blinded annotation, and offline replay
  maintainer.py    CLI and API for a new benchmark
tests/         numerical, leakage, matching, input-contract, and release checks
tools/         preparation, staged reproduction, figures, and release audit
provenance/    public manifests, checksums, and verification records
```

</details>

Raw benchmark text, original model identifiers, and response matrices are not
redistributed. Neither are annotation rationales, provider logs, or
credentials. Anonymous numeric annotation labels and aggregate
random-control/bootstrap replicates are included where they support statistical
replay.

## Scope and limitations

- **Observational families.** Family labels come from model identifiers and
  may conflate architecture, training data, and uploader practices. The
  owner-disjoint design and population perturbations reduce specific artifacts
  but cannot identify a causal family mechanism.
- **Five static benchmarks.** They are mostly closed-form and come from one
  response collection. MMLU and MMLU-Pro share lineage and are not independent
  replications.
- **Conditional residuals.** The spectral MIRT approximation is linear.
  Residual effects may still include nonlinear or unmeasured capability
  differences. The one-point band is operational, and DIF does not imply
  unfairness.

## License

- **Code, documentation, figures, and released result files:** [MIT](LICENSE),
  to the extent the authors hold rights in those materials.
- **Third-party materials:** dependencies, benchmark datasets, and question text
  keep their upstream licenses and terms. This license does not relicense
  RouterEval, MMLU-Pro, or other benchmark content; see the
  [data guide](docs/DATA.md).

Copyright (c) 2026 Qiaoyuan Zheng and Yiqu Yang.

## Citation

If you use this code or the released results, please cite:

```bibtex
@article{zheng2026near,
  title={Are Near-Tied LLM Rankings Robust to Family-DIF-Guided Benchmark Recomposition?},
  author={Zheng, Qiaoyuan and Yang, Yiqu},
  journal={arXiv preprint arXiv:2609.00482},
  year={2026}
}
```
