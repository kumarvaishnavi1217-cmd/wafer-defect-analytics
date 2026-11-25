import numpy as np
import pytest

SIZE = 52


def wafer_disk(size: int = SIZE) -> np.ndarray:
    """A clean wafer: 1 (pass) inside a circle, 0 (off-wafer) outside."""
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    inside = (yy - c) ** 2 + (xx - c) ** 2 <= (size / 2 - 1) ** 2
    return inside.astype(np.uint8)


def with_center_defect(w: np.ndarray, radius: float = 6) -> np.ndarray:
    w = w.copy()
    size = w.shape[0]
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    w[((yy - c) ** 2 + (xx - c) ** 2 <= radius ** 2) & (w > 0)] = 2
    return w


def with_edge_ring(w: np.ndarray, width: float = 3) -> np.ndarray:
    w = w.copy()
    size = w.shape[0]
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    w[(r >= size / 2 - 1 - width) & (w > 0)] = 2
    return w


def with_scratch(w: np.ndarray) -> np.ndarray:
    w = w.copy()
    for i in range(12, 40):
        if w[i, i] > 0:
            w[i, i] = 2
    return w


def with_random(w: np.ndarray, p: float = 0.15, seed: int = 0) -> np.ndarray:
    w = w.copy()
    rng = np.random.default_rng(seed)
    w[(rng.random(w.shape) < p) & (w > 0)] = 2
    return w


@pytest.fixture
def disk():
    return wafer_disk()
