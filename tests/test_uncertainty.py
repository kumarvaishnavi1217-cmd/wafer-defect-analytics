import numpy as np
import pytest

from wafervision.data import DieState
from wafervision.uncertainty import add_die_noise, decompose_uncertainty, error_detection_auroc, joint_confidence

from .conftest import wafer_disk, with_center_defect


def test_joint_confidence_is_probability_all_labels_right():
    p = np.array([[0.9, 0.1, 0.5], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(joint_confidence(p), [0.9 * 0.9 * 0.5, 1.0])


def test_decompose_uncertainty_agreeing_vs_disagreeing_members():
    agree = np.full((5, 1, 2), 0.5)          # members agree on an uncertain answer -> aleatoric only
    mean, total, aleatoric, epistemic = decompose_uncertainty(agree)
    np.testing.assert_allclose(mean, [[0.5, 0.5]])
    assert epistemic[0] == pytest.approx(0.0, abs=1e-9)
    assert aleatoric[0] == pytest.approx(total[0])

    disagree = np.array([[[0.01]], [[0.99]], [[0.01]], [[0.99]]])   # confident but contradictory
    _, total_d, aleatoric_d, epistemic_d = decompose_uncertainty(disagree)
    assert epistemic_d[0] > 0.5 * total_d[0]
    assert total_d[0] == pytest.approx(aleatoric_d[0] + epistemic_d[0])


def test_add_die_noise_flips_only_on_wafer_dies_at_requested_rate():
    w = with_center_defect(wafer_disk())
    maps = np.repeat(w[None], 50, axis=0)
    noisy = add_die_noise(maps, rate=0.05, seed=0)
    off = maps == DieState.OFF_WAFER
    assert (noisy[off] == DieState.OFF_WAFER).all()
    flipped = (noisy != maps) & ~off
    assert abs(flipped.sum() / (~off).sum() - 0.05) < 0.005
    assert set(np.unique(noisy[~off])) <= {DieState.PASS, DieState.FAIL}
    np.testing.assert_array_equal(add_die_noise(maps, 0.0, seed=0), maps)
    np.testing.assert_array_equal(add_die_noise(maps, 0.05, seed=3), add_die_noise(maps, 0.05, seed=3))


def test_error_detection_auroc():
    errors = np.array([0, 0, 0, 1, 1])
    assert error_detection_auroc(errors, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == pytest.approx(1.0)
    assert error_detection_auroc(errors, np.array([0.9, 0.8, 0.7, 0.2, 0.1])) == pytest.approx(0.0)
    assert np.isnan(error_detection_auroc(np.zeros(5), np.arange(5.0)))
