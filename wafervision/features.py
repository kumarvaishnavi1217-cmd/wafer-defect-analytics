"""Interpretable, physics-motivated descriptors of a wafer bin map.

Each defect pattern has a characteristic spatial signature:
* Center / Donut / Edge-Ring -> where failures sit radially      (radial profile)
* Edge-Loc / Loc             -> failures concentrated in one sector (sorted angular profile)
* Scratch                    -> a long, thin connected cluster      (cluster elongation)
* Random / Near-full         -> spatially independent failures / very high fail rate (join-count ratio)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import DieState

_EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


def _geometry(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised radius in [0, 1] and angle for every die, plus the on-wafer mask."""
    h, wd = w.shape
    yy, xx = np.mgrid[:h, :wd]
    cy, cx = (h - 1) / 2, (wd - 1) / 2
    r = np.hypot(yy - cy, xx - cx)
    on = w != DieState.OFF_WAFER
    r_max = r[on].max() if on.any() else 1.0
    return r / max(r_max, 1e-9), np.arctan2(yy - cy, xx - cx), on


def fail_rate(w: np.ndarray) -> float:
    on = w != DieState.OFF_WAFER
    return float((w[on] == DieState.FAIL).mean()) if on.any() else 0.0


def _binned_fail_rate(w: np.ndarray, coord: np.ndarray, edges: np.ndarray, on: np.ndarray) -> np.ndarray:
    fail = w == DieState.FAIL
    idx = np.clip(np.digitize(coord, edges[1:-1]), 0, len(edges) - 2)
    out = np.zeros(len(edges) - 1)
    for k in range(len(out)):
        sel = on & (idx == k)
        out[k] = fail[sel].mean() if sel.any() else 0.0
    return out


def radial_profile(w: np.ndarray, n_rings: int = 5) -> np.ndarray:
    """Fail rate in equal-width concentric rings, centre ring first."""
    r, _, on = _geometry(w)
    return _binned_fail_rate(w, r, np.linspace(0, 1 + 1e-9, n_rings + 1), on)


def angular_profile(w: np.ndarray, n_sectors: int = 8, sort: bool = True) -> np.ndarray:
    """Fail rate per angular sector. Sorted descending by default -> rotation invariant."""
    _, theta, on = _geometry(w)
    prof = _binned_fail_rate(w, theta, np.linspace(-np.pi, np.pi + 1e-9, n_sectors + 1), on)
    return np.sort(prof)[::-1] if sort else prof


def cluster_shape(w: np.ndarray) -> dict[str, float]:
    """Shape of the failure clusters (8-connected components of failed dies)."""
    fail = w == DieState.FAIL
    n_fail = int(fail.sum())
    if n_fail == 0:
        return {"largest_cluster_frac": 0.0, "elongation": 0.0, "n_clusters": 0.0, "largest_cluster_radius": 0.0}
    labels, n = ndimage.label(fail, structure=_EIGHT_CONNECTED)
    sizes = np.bincount(labels.ravel())[1:]
    largest = int(np.argmax(sizes)) + 1
    coords = np.argwhere(labels == largest).astype(float)
    # principal axes of the cluster; +1/12 is the variance of a unit pixel (keeps lines finite)
    cov = np.cov(coords.T) if len(coords) > 1 else np.zeros((2, 2))
    eig = np.sort(np.linalg.eigvalsh(cov + np.eye(2) / 12))[::-1]
    r, _, _ = _geometry(w)
    cy, cx = coords.mean(0).round().astype(int)
    return {
        "largest_cluster_frac": float(sizes.max() / n_fail),
        "elongation": float(np.sqrt(eig[0] / eig[1])),
        "n_clusters": float(n),
        "largest_cluster_radius": float(r[cy, cx]),
    }


def spatial_clustering(w: np.ndarray) -> float:
    """Join-count ratio: observed share of fail-fail neighbour pairs / share expected if failures were
    independent (p^2). ~1 for random failures, >>1 for spatially systematic defects."""
    on = w != DieState.OFF_WAFER
    fail = (w == DieState.FAIL) & on
    p = fail.sum() / max(on.sum(), 1)
    if p == 0:
        return 0.0
    both_on = np.concatenate([(on[:, 1:] & on[:, :-1]).ravel(), (on[1:, :] & on[:-1, :]).ravel()])
    both_fail = np.concatenate([(fail[:, 1:] & fail[:, :-1]).ravel(), (fail[1:, :] & fail[:-1, :]).ravel()])
    observed = both_fail.sum() / max(both_on.sum(), 1)
    return float(observed / p**2)


class WaferFeatureExtractor:
    """Turns wafer maps into a fixed-length, named feature matrix (scikit-learn style)."""

    def __init__(self, n_rings: int = 5, n_sectors: int = 8):
        self.n_rings, self.n_sectors = n_rings, n_sectors

    @property
    def feature_names(self) -> list[str]:
        return (["fail_rate"]
                + [f"ring_{k}" for k in range(self.n_rings)]
                + [f"sector_rank_{k}" for k in range(self.n_sectors)]
                + ["sector_cv", "edge_to_center_ratio",
                   "largest_cluster_frac", "log_elongation", "log_n_clusters", "largest_cluster_radius",
                   "log_join_count_ratio"])

    def _one(self, w: np.ndarray) -> np.ndarray:
        rings = radial_profile(w, self.n_rings)
        sectors = angular_profile(w, self.n_sectors)
        cs = cluster_shape(w)
        sector_cv = sectors.std() / sectors.mean() if sectors.mean() > 0 else 0.0
        edge_center = (rings[-1] + 1e-3) / (rings[0] + 1e-3)
        return np.concatenate([
            [fail_rate(w)], rings, sectors,
            [sector_cv, np.log(edge_center),
             cs["largest_cluster_frac"], np.log1p(cs["elongation"]), np.log1p(cs["n_clusters"]),
             cs["largest_cluster_radius"], np.log1p(spatial_clustering(w))],
        ])

    def transform(self, maps: np.ndarray) -> np.ndarray:
        return np.stack([self._one(w) for w in maps]).astype(np.float64)
