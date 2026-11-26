# Results

Test set: 5703 wafers, never seen in training or calibration (duplicate-aware split). 95% bootstrap confidence intervals in brackets.

## Data quality audit

| Check | Result |
|---|---|
| Wafer maps | 38015 |
| Unique maps | 36991 |
| Maps in exact-duplicate groups | 2047 |
| Duplicate groups with conflicting labels | 0 |
| Undocumented die values (value: pixel count) | {3: 214} |
| Maps containing undocumented values | 105 |
| Defects per wafer (count: wafers) | {0: 1000, 1: 7015, 2: 13000, 3: 13000, 4: 4000} |


## Classification (test set, after temperature scaling)

| Model | Exact match % | Macro F1 % | Micro F1 | Hamming loss | ECE before → after | T |
|---|---:|---:|---:|---:|---:|---:|
| Feature baseline (GBT) | 75.57 [74.45, 76.75] | 93.87 [92.34, 95.07] | 0.9302 | 0.0402 | 0.0027 → 0.0026 | 0.98 |
| CNN (single) | 97.67 [97.28, 98.07] | 98.48 [97.20, 99.50] | 0.9940 | 0.0035 | 0.0022 → 0.0012 | 0.79 |
| CNN + MC dropout (T=30) | 97.67 [97.28, 98.04] | 98.48 [97.22, 99.49] | 0.9940 | 0.0035 | 0.0048 → 0.0013 | 0.74 |
| CNN deep ensemble (M=5) | 97.77 [97.39, 98.14] | 98.45 [97.15, 99.44] | 0.9943 | 0.0033 | 0.0028 → 0.0012 | 0.78 |

McNemar exact test on per-wafer exact match: ensemble vs baseline p < 1e-300; ensemble vs single CNN p = 0.44.

## Exact match by number of defects per wafer

| Model | 0 defects | 1 defects | 2 defects | 3 defects | 4 defects |
|---|---:|---:|---:|---:|---:|
| Feature baseline (GBT) | 100.00 | 93.64 | 73.23 | 67.85 | 70.50 |
| CNN deep ensemble (M=5) | 100.00 | 98.48 | 98.36 | 97.18 | 96.00 |

Hardest label combinations for the ensemble: Near-full 87.0% (n=23); Edge-Loc+Loc+Scratch 92.0% (n=150); Center+Edge-Loc+Loc+Scratch 94.0% (n=150); Center+Loc+Scratch 94.0% (n=150); Donut+Edge-Ring+Loc+Scratch 95.3% (n=150); Donut+Loc+Scratch 95.3% (n=150).

## Uncertainty: selective prediction and error detection

| Model | Acc. @ 90% coverage | Acc. @ 95% coverage | Coverage @ 99% acc. | Coverage @ 99.5% acc. | AUROC(error, 1-conf) | AUROC(error, epistemic) |
|---|---:|---:|---:|---:|---:|---:|
| CNN (single) | 99.30% | 98.95% | 94.7% | 83.3% | 0.905 | — |
| CNN + MC dropout (T=30) | 99.24% | 98.91% | 93.8% | 74.9% | 0.899 | 0.868 |
| CNN deep ensemble (M=5) | 99.32% | 98.98% | 94.7% | 85.7% | 0.905 | 0.885 |
| Feature baseline (GBT) | 79.85% | 78.05% | 11.4% | 3.1% | 0.802 | — |

## Robustness to simulated measurement noise

Random pass↔fail flips of on-wafer dies at test time (models trained on clean data).

| Noise | 0% | 1% | 2% | 5% | 10% | 15% |
|---|---:|---:|---:|---:|---:|---:|
| Baseline exact match | 75.6 | 70.4 | 61.4 | 36.1 | 18.3 | 11.1 |
| Ensemble exact match | 97.8 | 97.5 | 96.5 | 87.2 | 64.9 | 37.5 |
| Ensemble mean epistemic unc. | 0.0062 | 0.0104 | 0.0244 | 0.0790 | 0.0977 | 0.1149 |
| Ensemble wafers flagged for review | 5.3% | 6.9% | 11.9% | 30.3% | 57.1% | 70.7% |

