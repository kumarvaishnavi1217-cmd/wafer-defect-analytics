import numpy as np
import pytest

from wafervision.data import (
    DEFECT_TYPES,
    DieState,
    WaferDataset,
    audit,
    clean,
    grouped_stratified_split,
)

from .conftest import wafer_disk, with_center_defect


def _toy_dataset(n_per_combo: int = 20, seed: int = 0) -> WaferDataset:
    """Distinct maps for three label combos, plus a few exact duplicates."""
    rng = np.random.default_rng(seed)
    maps, labels = [], []
    combos = [np.zeros(8), np.eye(8)[0], np.eye(8)[0] + np.eye(8)[3]]
    for combo in combos:
        for _ in range(n_per_combo):
            w = wafer_disk()
            w[(rng.random(w.shape) < 0.05) & (w > 0)] = 2   # unique noise -> distinct maps
            maps.append(w)
            labels.append(combo)
    maps, labels = np.stack(maps).astype(np.uint8), np.stack(labels).astype(np.uint8)
    # duplicate the first 5 maps of each combo
    dup_idx = np.concatenate([np.arange(5) + k * n_per_combo for k in range(3)])
    return WaferDataset(np.concatenate([maps, maps[dup_idx]]), np.concatenate([labels, labels[dup_idx]]))


def test_defect_types_match_mixedwm38_order():
    assert DEFECT_TYPES == ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random")


def test_die_states():
    assert (DieState.OFF_WAFER, DieState.PASS, DieState.FAIL) == (0, 1, 2)


def test_dataset_validates_shapes():
    with pytest.raises(ValueError):
        WaferDataset(np.zeros((3, 52, 52), np.uint8), np.zeros((2, 8), np.uint8))
    with pytest.raises(ValueError):
        WaferDataset(np.zeros((3, 52, 52), np.uint8), np.zeros((3, 7), np.uint8))


def test_dataset_subset_and_combo_names():
    ds = _toy_dataset()
    sub = ds.subset(np.array([0, 25]))
    assert len(sub) == 2
    assert list(sub.combo_names()) == ["Normal", "Center"]
    assert ds.combo_names()[45] == "Center+Edge-Ring"


def test_audit_counts_duplicates_and_invalid_values():
    ds = _toy_dataset()
    maps = ds.maps.copy()
    maps[0, 26, 26] = 3
    maps[1, 20, 20] = 3
    maps[1, 20, 21] = 3
    report = audit(WaferDataset(maps, ds.labels))
    assert report.n_maps == 75
    # 60 distinct maps; editing maps 0 and 1 splits each from its duplicate -> 62 unique
    assert report.n_unique_maps == 62
    assert report.n_maps_in_duplicate_groups == 2 * (15 - 2)
    assert report.invalid_value_counts == {3: 3}
    assert report.n_maps_with_invalid_values == 2
    assert report.n_conflicting_duplicate_groups == 0


def test_audit_detects_label_conflicts():
    ds = _toy_dataset()
    labels = ds.labels.copy()
    labels[-1] = np.eye(8)[6]   # a duplicate map now carries a different label
    assert audit(WaferDataset(ds.maps, labels)).n_conflicting_duplicate_groups == 1


def test_clean_maps_invalid_values_to_fail_and_keeps_valid():
    w = with_center_defect(wafer_disk())
    dirty = w.copy()
    dirty[30, 30] = 3
    out = clean(dirty[None])[0]
    assert out[30, 30] == DieState.FAIL
    np.testing.assert_array_equal(np.delete(out.ravel(), 30 * 52 + 30), np.delete(w.ravel(), 30 * 52 + 30))
    assert out.dtype == np.uint8


def test_split_keeps_duplicates_together_and_is_disjoint():
    ds = _toy_dataset()
    split = grouped_stratified_split(ds, fractions=(0.6, 0.2, 0.2), seed=0)
    sets = [set(split.train), set(split.val), set(split.test)]
    assert sum(len(s) for s in sets) == len(ds)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    # every exact-duplicate group lives in exactly one split
    keys = [m.tobytes() for m in ds.maps]
    for part in (split.train, split.val, split.test):
        part_keys = {keys[i] for i in part}
        others = set(range(len(ds))) - set(part)
        assert not part_keys & {keys[i] for i in others}


def test_split_is_stratified_and_reproducible():
    ds = _toy_dataset(n_per_combo=100)
    a = grouped_stratified_split(ds, fractions=(0.7, 0.15, 0.15), seed=1)
    b = grouped_stratified_split(ds, fractions=(0.7, 0.15, 0.15), seed=1)
    np.testing.assert_array_equal(a.test, b.test)
    names = ds.combo_names()
    for combo in ("Normal", "Center", "Center+Edge-Ring"):
        frac = np.mean(names[a.test] == combo)
        assert abs(frac - 1 / 3) < 0.08
