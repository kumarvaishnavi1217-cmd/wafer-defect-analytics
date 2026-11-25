# Design notes

## Problem

Wafer bin maps come from electrical wafer test. Every die on the wafer is probed and marked as pass or fail. The spatial pattern of the failed dies points to the process step that caused them:

| Pattern | Typical root cause |
|---|---|
| Center | non-uniform deposition or etch at the wafer centre |
| Donut | ring-shaped process non-uniformity |
| Edge-Ring / Edge-Loc | edge exposure, wafer handling, edge bead |
| Loc | localised contamination |
| Scratch | mechanical damage (CMP, handling) |
| Random | particles, random defects |
| Near-full | gross process failure |

A wafer can show several patterns at once, so the task is **multi-label** classification over 8 patterns, giving 38 combinations in total.

## Data: MixedWM38 and its caveats

- 38,015 maps of 52×52 dies. Die values are 0 = off-wafer, 1 = pass, 2 = fail.
- **Synthetic share.** The dataset authors generated part of the data with a GAN to balance the classes, and the dataset doesn't mark which maps are real. All results here therefore describe performance on this benchmark distribution. They are not a guarantee of performance on a production fab's data.
- **The audit (`wafervision.data.audit`) found two problems:**
  - 2,047 maps belong to exact-duplicate groups (1,024 duplicate copies), with no conflicting labels. A random split would put copies of the same wafer in both train and test and inflate the scores. `grouped_stratified_split` assigns whole duplicate groups to one split and stratifies by label combination.
  - 214 die values of `3`, which is undocumented, spread across 105 maps. They always appear inside the wafer, next to failed dies. `clean` maps them to FAIL, and the count is reported.

## Models

| Model | Why it is included |
|---|---|
| Feature baseline: gradient-boosted trees on 21 physics-motivated features | Interpretable, fast, and a strong check on whether deep learning is needed. Features: fail rate, a 5-ring radial profile, an 8-sector angular profile sorted for rotation invariance, edge/centre ratio, size and elongation of the largest failure cluster (principal axes), number of clusters, and a join-count spatial-autocorrelation ratio (about 1 for random failures). |
| CNN, 3 conv blocks with global average pooling (about 0.3M parameters) | Learns spatial patterns directly from one-hot die states. Rotation and flip augmentation encodes the physical symmetry of the wafer. |
| Deep ensemble of 5 CNNs | Better accuracy plus *epistemic* uncertainty, measured as member disagreement. |
| MC dropout with 30 passes | A cheaper single-model approximation of Bayesian uncertainty, for comparison. |

**Calibration.** For each model, one temperature is fitted on the validation split by minimising negative log-likelihood. It is evaluated on the untouched test split with expected calibration error (ECE).

**Uncertainty decomposition.** For an ensemble or set of MC samples, total predictive entropy = aleatoric part (mean entropy of the members) + epistemic part (mutual information between prediction and model).

**Selective prediction.** A wafer's *joint confidence* is ∏ max(p, 1−p) over its 8 labels. Wafers below a threshold are sent to human review. The coverage-accuracy curve shows the trade-off; in a fab this is the "auto-disposition rate vs. error rate" decision.

**Robustness.** At test time, a fraction of on-wafer dies is flipped (pass↔fail) to simulate test or measurement noise. We track accuracy, epistemic uncertainty, and how many wafers the ensemble flags for review.

## Statistics

- 95% percentile bootstrap CIs on exact match (1,000 resamples) and macro-F1 (200 resamples).
- The exact McNemar test compares models on per-wafer correctness. The two models are scored on the same test wafers, so a paired test is the right one.

## Software design

```
wafervision/
  data.py         WaferDataset (immutable, validated), DieState enum, audit(), clean(), grouped_stratified_split()
  features.py     pure functions + WaferFeatureExtractor (fit-free transformer)
  models.py       FeatureBaseline (fit / predict_proba), WaferCNN (nn.Module + mc_dropout_logits), train_cnn()
  evaluation.py   metrics, ECE, TemperatureScaler (fit / transform), bootstrap_ci, mcnemar_test, coverage curve
  uncertainty.py  joint_confidence, decompose_uncertainty, add_die_noise, error_detection_auroc
  pipeline.py     cached experiment stages (prepare / baseline / cnn / evaluate)
  report.py       figures + RESULTS.md
  cli.py          `wafervision <stage>`
```

- **Test-driven.** Each library module was specified by its tests first. The git history shows the cycle: a `test: … (red)` commit with failing tests, followed by a `feat: … (green)` commit with the implementation. The tests use synthetic wafers with known defects (`tests/conftest.py`), so CI never needs the dataset.
- **CI.** GitHub Actions (`.github/workflows/ci.yml`) and Azure DevOps (`azure-pipelines.yml`, a Python 3.11/3.12 matrix that publishes JUnit test results and Cobertura coverage) run the same lint and test steps.
- **Reproducibility.** Every random step is seeded (split, augmentation, initialisation, noise). Stages cache their outputs in `data/processed/` and `results/`.
