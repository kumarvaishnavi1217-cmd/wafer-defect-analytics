"""Figures and results/RESULTS.md from the cached pipeline outputs."""
from __future__ import annotations

import json

import matplotlib
import numpy as np

from .data import DEFECT_TYPES, combo_name
from .evaluation import reliability_curve
from .pipeline import RESULTS, load_clean, load_prepared

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

FIG = RESULTS / "figures"
WAFER_CMAP = ListedColormap(["#ffffff", "#9ecae1", "#d62728"])   # off-wafer / pass / fail


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=140)
    plt.close(fig)


def fig_examples(ds):
    names = np.array([combo_name(r) for r in ds.labels])
    picks = list(DEFECT_TYPES) + ["Center+Edge-Ring", "Donut+Scratch", "Edge-Loc+Loc+Scratch",
                                  "Center+Edge-Loc+Loc+Scratch"]
    fig, axes = plt.subplots(2, 6, figsize=(13, 5.6))
    for ax, combo in zip(axes.ravel(), ["Normal"] + picks[:11]):
        idx = np.flatnonzero(names == combo)
        ax.imshow(ds.maps[idx[0]], cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(combo.replace("+", "+\n"), fontsize=8)
        ax.axis("off")
    fig.suptitle("MixedWM38 wafer maps (blue = pass die, red = fail die)", fontsize=11)
    _save(fig, "examples.png")


def fig_radial_profiles(ds, feats):
    names = np.array([combo_name(r) for r in ds.labels])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    rings = feats[:, 1:6]
    for combo in ["Normal", "Center", "Donut", "Edge-Ring", "Edge-Loc", "Loc", "Scratch", "Random"]:
        sel = names == combo
        ax.plot(np.arange(5), rings[sel].mean(0), marker="o", label=combo)
    ax.set_xticks(range(5), ["centre", "", "mid", "", "edge"])
    ax.set_ylabel("mean fail rate in ring")
    ax.set_title("Radial failure signature by defect type (single-defect wafers)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    _save(fig, "radial_profiles.png")


def fig_reliability(arr, res):
    names = list(arr["names"])
    y = arr["y_te"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, prefix, title in ((axes[0], "raw", "before temperature scaling"),
                              (axes[1], "cal", "after temperature scaling (fit on validation)")):
        ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1)
        for i, n in enumerate(names):
            conf, acc, _ = reliability_curve(y, arr[f"{prefix}_{i}"])
            ece = res["models"][n]["ece_raw" if prefix == "raw" else "ece_calibrated"]
            ax.plot(conf, acc, marker="o", ms=3, label=f"{n} (ECE {ece:.4f})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("predicted probability")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("observed frequency")
    _save(fig, "reliability.png")


def fig_coverage(arr):
    from .evaluation import coverage_accuracy_curve
    from .uncertainty import joint_confidence

    y = arr["y_te"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, n in enumerate(arr["names"]):
        p = arr[f"cal_{i}"]
        ok = ((p >= 0.5) == y.astype(bool)).all(1)
        cov, acc = coverage_accuracy_curve(ok, joint_confidence(p))
        ax.plot(cov, acc, label=n)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("coverage (share of wafers classified automatically)")
    ax.set_ylabel("exact-match accuracy on accepted wafers")
    ax.set_title("Selective prediction: abstain on low-confidence wafers")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "coverage_accuracy.png")


def fig_robustness(res):
    r = res["robustness"]
    rate = np.array(r["rate"]) * 100
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(rate, r["baseline"], marker="o", label="Feature baseline (GBT)")
    ax.plot(rate, r["ensemble"], marker="o", label="CNN deep ensemble")
    ax.set_xlabel("simulated die-flip noise (% of on-wafer dies)")
    ax.set_ylabel("exact-match accuracy")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(rate, r["ensemble_abstain_rate_at_clean_99"], ls="--", color="C3", marker="s", ms=4,
             label="ensemble abstention rate")
    ax2.set_ylabel("share of wafers flagged for review", color="C3")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, frameon=False, fontsize=8, loc="center left")
    ax.set_title("Robustness to measurement noise")
    _save(fig, "robustness.png")


def fig_per_class(res):
    names = ["Feature baseline (GBT)", next(k for k in res["models"] if k.startswith("CNN deep"))]
    x = np.arange(len(DEFECT_TYPES))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, n in enumerate(names):
        ax.bar(x + (i - 0.5) * 0.38, [res["models"][n]["per_class_f1"][d] for d in DEFECT_TYPES], 0.38, label=n)
    ax.set_xticks(x, DEFECT_TYPES, fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("F1 (test)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "per_class_f1.png")


def _ci(t, pct=True):
    f = 100 if pct else 1
    return f"{t[0] * f:.2f} [{t[1] * f:.2f}, {t[2] * f:.2f}]"


def _p(p: float) -> str:
    return "< 1e-300" if p == 0 else f"= {p:.2g}"


def write_markdown(res, dq_md: str) -> str:
    L = ["# Results", "", (f"Test set: {res['n_test']} wafers, never seen in training or calibration "
         "(duplicate-aware split). 95% bootstrap confidence intervals in brackets."), "",
         "## Data quality audit", "", dq_md, "",
         "## Classification (test set, after temperature scaling)", "",
         "| Model | Exact match % | Macro F1 % | Micro F1 | Hamming loss | ECE before → after | T |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for n, m in res["models"].items():
        L.append(f"| {n} | {_ci(m['exact_match'])} | {_ci(m['macro_f1'])} | {m['micro_f1']:.4f} | "
                 f"{m['hamming_loss']:.4f} | {m['ece_raw']:.4f} → {m['ece_calibrated']:.4f} | {m['temperature']:.2f} |")
    s = res["significance"]
    L += ["", (f"McNemar exact test on per-wafer exact match: ensemble vs baseline p {_p(s['ensemble_vs_baseline_p'])}; "
          f"ensemble vs single CNN p {_p(s['ensemble_vs_single_p'])}."), "",
          "## Exact match by number of defects per wafer", "",
          "| Model | " + " | ".join(f"{k} defects" for k in next(iter(res["exact_match_by_n_defects"].values()))) + " |",
          "|---|" + "---:|" * len(next(iter(res["exact_match_by_n_defects"].values())))]
    for n, d in res["exact_match_by_n_defects"].items():
        L.append(f"| {n} | " + " | ".join(f"{v * 100:.2f}" for v in d.values()) + " |")
    L += ["", "Hardest label combinations for the ensemble: " +
          "; ".join(f"{c} {a * 100:.1f}% (n={k})" for c, a, k in res["hardest_combinations_ensemble"]) + ".", "",
          "## Uncertainty: selective prediction and error detection", "",
          ("| Model | Acc. @ 90% coverage | Acc. @ 95% coverage | Coverage @ 99% acc. | Coverage @ 99.5% acc. | "
          "AUROC(error, 1-conf) | AUROC(error, epistemic) |"), "|---|---:|---:|---:|---:|---:|---:|"]
    for n, u in res["uncertainty"].items():
        epi = u.get("auroc_error_vs_epistemic")
        L.append(f"| {n} | {u['acc_at_coverage_0.90'] * 100:.2f}% | {u['acc_at_coverage_0.95'] * 100:.2f}% | "
                 f"{u['coverage_at_acc_0.99'] * 100:.1f}% | {u['coverage_at_acc_0.995'] * 100:.1f}% | "
                 f"{u['auroc_error_vs_1-joint_conf']:.3f} | {'—' if epi is None else f'{epi:.3f}'} |")
    r = res["robustness"]
    L += ["", "## Robustness to simulated measurement noise", "",
          "Random pass↔fail flips of on-wafer dies at test time (models trained on clean data).", "",
          "| Noise | " + " | ".join(f"{x * 100:.0f}%" for x in r["rate"]) + " |", "|---|" + "---:|" * len(r["rate"]),
          "| Baseline exact match | " + " | ".join(f"{v * 100:.1f}" for v in r["baseline"]) + " |",
          "| Ensemble exact match | " + " | ".join(f"{v * 100:.1f}" for v in r["ensemble"]) + " |",
          "| Ensemble mean epistemic unc. | " + " | ".join(f"{v:.4f}" for v in r["ensemble_epistemic"]) + " |",
          "| Ensemble wafers flagged for review | " + " | ".join(f"{v * 100:.1f}%" for v in
                                                         r["ensemble_abstain_rate_at_clean_99"]) + " |", ""]
    return "\n".join(L) + "\n"


def build_report():
    ds = load_clean()
    _, _, _, feats = load_prepared()
    res = json.loads((RESULTS / "results.json").read_text())
    arr = np.load(RESULTS / "eval_arrays.npz", allow_pickle=True)
    fig_examples(ds)
    fig_radial_profiles(ds, feats)
    fig_reliability(arr, res)
    fig_coverage(arr)
    fig_robustness(res)
    fig_per_class(res)
    md = write_markdown(res, (RESULTS / "data_quality.md").read_text())
    (RESULTS / "RESULTS.md").write_text(md)
    print(md)
