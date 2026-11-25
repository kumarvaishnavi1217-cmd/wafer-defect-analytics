"""Metrics, calibration and statistical testing for multi-label wafer defect classification."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import f1_score


def multilabel_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Exact match (all 8 labels right), Hamming loss, micro/macro F1 and per-class F1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "exact_match": float((y_pred == y_true).all(axis=1).mean()),
        "hamming_loss": float((y_pred != y_true).mean()),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, zero_division=0).astype(float),
    }


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 15) -> float:
    """ECE over binary events (flatten multi-label problems first): sum_b |acc_b - conf_b| * n_b / n."""
    y_true, prob = np.asarray(y_true).ravel(), np.asarray(prob).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            ece += sel.mean() * abs(y_true[sel].mean() - prob[sel].mean())
    return float(ece)


def reliability_curve(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 15):
    y_true, prob = np.asarray(y_true).ravel(), np.asarray(prob).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    conf, acc, count = [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            conf.append(prob[sel].mean())
            acc.append(y_true[sel].mean())
            count.append(int(sel.sum()))
    return np.array(conf), np.array(acc), np.array(count)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class TemperatureScaler:
    """Post-hoc calibration: divide logits by a single temperature fitted on held-out data (NLL)."""

    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, y: np.ndarray) -> TemperatureScaler:
        logits, y = np.asarray(logits, float), np.asarray(y, float)

        def nll(log_t):
            p = np.clip(_sigmoid(logits / np.exp(log_t)), 1e-7, 1 - 1e-7)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        res = optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(logits, float) / self.temperature)


def bootstrap_ci(metric: Callable[..., float], *arrays: np.ndarray, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI of metric(*arrays), resampling rows jointly."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    point = float(metric(*arrays))
    stats_ = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats_[b] = metric(*(a[idx] for a in arrays))
    lo, hi = np.quantile(stats_, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Exact (binomial) McNemar test p-value on paired per-sample correctness."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def coverage_accuracy_curve(correct: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy when only the k most confident predictions are accepted, for k = 1..n."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    c = np.asarray(correct, float)[order]
    k = np.arange(1, len(c) + 1)
    return k / len(c), np.cumsum(c) / k
