"""Uncertainty quantification utilities and a simple measurement-noise model."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import DieState

_EPS = 1e-12


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def joint_confidence(probs: np.ndarray) -> np.ndarray:
    """P(all labels of a wafer are predicted correctly), assuming independent label errors."""
    return np.prod(np.maximum(probs, 1 - probs), axis=1)


def decompose_uncertainty(member_probs: np.ndarray):
    """Split predictive uncertainty of an ensemble / MC-dropout sample (M, n, C) into
    total = H[mean p], aleatoric = mean H[p_m], epistemic = total - aleatoric (mutual information),
    each summed over the C binary labels. Returns (mean_probs, total, aleatoric, epistemic)."""
    mean = member_probs.mean(axis=0)
    total = _binary_entropy(mean).sum(axis=1)
    aleatoric = _binary_entropy(member_probs).mean(axis=0).sum(axis=1)
    return mean, total, aleatoric, np.maximum(total - aleatoric, 0.0)


def add_die_noise(maps: np.ndarray, rate: float, seed: int = 0) -> np.ndarray:
    """Flip pass <-> fail for a random `rate` fraction of on-wafer dies (simulated test/measurement noise)."""
    rng = np.random.default_rng(seed)
    out = maps.copy()
    on = maps != DieState.OFF_WAFER
    flip = on & (rng.random(maps.shape) < rate)
    out[flip] = np.where(maps[flip] == DieState.PASS, DieState.FAIL, DieState.PASS)
    return out


def error_detection_auroc(errors: np.ndarray, uncertainty: np.ndarray) -> float:
    """How well an uncertainty score ranks wrong predictions above right ones (0.5 = useless)."""
    errors = np.asarray(errors).astype(int)
    if errors.min() == errors.max():
        return float("nan")
    return float(roc_auc_score(errors, uncertainty))
