# WaferVision: Defect Pattern Analytics for Semiconductor Wafer Maps

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

WaferVision classifies **mixed-type defect patterns on semiconductor wafer maps**: where failed dies sit on a wafer after electrical test, and which process problems that pattern points to. It covers the full path from data-quality audit and statistical analysis to calibrated, uncertainty-aware models that know when to hand a wafer to a human.

**Data:** [MixedWM38](https://github.com/Junliangwangdhu/WaferMap) has 38,015 wafer maps (52×52 dies) with 8 basic defect patterns (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random). A wafer can carry up to 4 of them at once, which gives 38 label combinations.

**Stack:** Python · PyTorch · scikit-learn · SciPy · NumPy · pandas · pytest · GitHub Actions · Azure DevOps Pipelines

## What's inside

| Area | Implementation |
|---|---|
| **Data-quality audit** | Found **2,047 maps in exact-duplicate groups** and **214 undocumented die values** (`3`) in 105 maps. Results are in [results/data_quality.md](results/data_quality.md). |
| **Leakage-free evaluation** | Whole duplicate groups go to a single split, stratified by label combination, so no test wafer has a copy in training (`grouped_stratified_split`). |
| **Physics-motivated features** | Radial and angular fail-rate profiles, failure-cluster size and elongation (principal axes), and a join-count spatial-autocorrelation ratio. These feed an interpretable gradient-boosting baseline. |
| **Deep learning** | A compact CNN on one-hot die states, with rotation/flip augmentation that encodes the wafer's physical symmetry. |
| **Uncertainty** | A 5-model deep ensemble and Monte Carlo dropout. Uncertainty is split into aleatoric and epistemic parts. Temperature scaling is fitted on validation data. |
| **Selective prediction** | A per-wafer joint confidence score sends low-confidence wafers to human review. The coverage-accuracy trade-off is reported. |
| **Robustness** | Accuracy and uncertainty under simulated die-flip measurement noise. |
| **Statistics** | Bootstrap 95% CIs and an exact McNemar test for paired model comparison. |
| **Engineering** | Built test-first (red → green commits), object-oriented design, 29 unit tests on synthetic wafers, and CI on **GitHub Actions** and **Azure Pipelines**. |

<p align="center"><img src="results/figures/examples.png" width="780" alt="Example wafer maps"></p>

## Results

> The full evaluation (ensemble training, then calibration, uncertainty and robustness analysis) is running. This section will be updated with the test-set numbers and figures from [results/RESULTS.md](results/RESULTS.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # 29 tests, no dataset needed
wafervision all             # download data -> audit/split -> baseline -> CNN ensemble -> evaluate -> report
```

Stages can be run on their own: `wafervision prepare | baseline | cnn | evaluate | report`. Outputs are cached in `data/processed/` and `results/`.

## Repository layout

```
wafervision/   data model + audit + split, features, models, evaluation, uncertainty, pipeline, report, CLI
tests/         unit tests on synthetic wafers with known defects
results/       data-quality report, RESULTS.md, figures
docs/          DESIGN.md: problem, data caveats, modelling and software design decisions
```

## Caveats

Part of MixedWM38 was generated with a GAN by the dataset authors to balance the classes, and those maps aren't marked. Results describe performance on this benchmark. They are not a guarantee of performance on a specific production fab. See [docs/DESIGN.md](docs/DESIGN.md).

## Reference

J. Wang, C. Xu, Z. Yang, J. Zhang, X. Li. *Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition.* IEEE Transactions on Semiconductor Manufacturing, 2020.

## License

MIT
