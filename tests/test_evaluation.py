import numpy as np
import pytest

from wafervision.evaluation import (
    TemperatureScaler,
    bootstrap_ci,
    coverage_accuracy_curve,
    expected_calibration_error,
    mcnemar_test,
    multilabel_metrics,
)


def test_multilabel_metrics_perfect_and_known_values():
    y = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 0]])
    perfect = multilabel_metrics(y, y.astype(float))
    assert perfect["exact_match"] == 1.0 and perfect["hamming_loss"] == 0.0 and perfect["macro_f1"] == 1.0

    pred = y.copy().astype(float)
    pred[1, 2] = 0   # one wrong label in one wafer
    m = multilabel_metrics(y, pred)
    assert m["exact_match"] == pytest.approx(0.75)
    assert m["hamming_loss"] == pytest.approx(1 / 12)
    assert m["per_class_f1"][2] == pytest.approx(0.0)   # class 2 had a single positive, now missed


def test_ece_zero_for_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01
    over = np.where(p > 0.5, 0.99, 0.01)   # same ranking, overconfident probabilities
    assert expected_calibration_error(y, over) > 0.15


def test_temperature_scaler_recovers_overconfidence():
    rng = np.random.default_rng(1)
    true_logits = rng.normal(0, 2, (20_000, 4))
    y = (rng.uniform(size=true_logits.shape) < 1 / (1 + np.exp(-true_logits))).astype(float)
    scaler = TemperatureScaler().fit(3.0 * true_logits, y)   # model 3x overconfident
    assert scaler.temperature == pytest.approx(3.0, rel=0.1)
    calibrated = scaler.transform(3.0 * true_logits)
    assert expected_calibration_error(y.ravel(), calibrated.ravel()) < 0.02


def test_bootstrap_ci_contains_point_and_is_reproducible():
    rng = np.random.default_rng(2)
    correct = rng.uniform(size=2000) < 0.9
    point, lo, hi = bootstrap_ci(np.mean, correct, n_boot=500, seed=0)
    assert lo < point < hi and point == pytest.approx(correct.mean())
    assert hi - lo < 0.04
    assert bootstrap_ci(np.mean, correct, n_boot=500, seed=0) == (point, lo, hi)


def test_mcnemar():
    a = np.array([True] * 50 + [False] * 50)
    assert mcnemar_test(a, a) == pytest.approx(1.0)
    b = np.array([True] * 95 + [False] * 5)
    assert mcnemar_test(a, b) < 1e-6


def test_coverage_accuracy_curve():
    correct = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
    confidence = np.array([0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    cov, acc = coverage_accuracy_curve(correct, confidence)
    assert cov[0] == pytest.approx(1 / 8) and acc[0] == 1.0
    assert cov[-1] == 1.0 and acc[-1] == pytest.approx(correct.mean())
    assert acc[2] == 1.0 and acc[3] == pytest.approx(0.75)
