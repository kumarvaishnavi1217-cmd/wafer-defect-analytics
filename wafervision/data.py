"""Wafer-map dataset model, data-quality audit, cleaning and leakage-free splitting.

MixedWM38 (Wang et al., IEEE TSM 2020): 52x52 wafer bin maps from electrical wafer test.
Die states: 0 = off-wafer, 1 = pass, 2 = fail. Labels are multi-hot over 8 basic defect
patterns; a wafer may carry up to 4 at once ("mixed-type" defects).
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import numpy as np

DEFECT_TYPES: tuple[str, ...] = ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random")
N_CLASSES = len(DEFECT_TYPES)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GDRIVE_ID = "1M59pX-lPqL9APBIbp2AKQRTvngeUK8Va"   # official link from github.com/Junliangwangdhu/WaferMap


class DieState(IntEnum):
    OFF_WAFER = 0
    PASS = 1
    FAIL = 2


@dataclass(frozen=True)
class WaferDataset:
    maps: np.ndarray     # (n, H, W) uint8 die states
    labels: np.ndarray   # (n, 8) multi-hot

    def __post_init__(self):
        if self.maps.ndim != 3:
            raise ValueError(f"maps must be (n, H, W), got {self.maps.shape}")
        if self.labels.shape != (len(self.maps), N_CLASSES):
            raise ValueError(f"labels must be ({len(self.maps)}, {N_CLASSES}), got {self.labels.shape}")

    def __len__(self) -> int:
        return len(self.maps)

    def subset(self, idx: np.ndarray) -> WaferDataset:
        return WaferDataset(self.maps[idx], self.labels[idx])

    def combo_names(self) -> np.ndarray:
        """Human-readable label combination per wafer, e.g. 'Center+Edge-Ring' or 'Normal'."""
        return np.array([combo_name(row) for row in self.labels])


def combo_name(row: np.ndarray) -> str:
    names = [DEFECT_TYPES[i] for i in np.flatnonzero(row)]
    return "+".join(names) if names else "Normal"


def map_keys(maps: np.ndarray) -> list[str]:
    """Content hash per map, used to find exact duplicates."""
    return [hashlib.blake2b(np.ascontiguousarray(m).tobytes(), digest_size=12).hexdigest() for m in maps]


@dataclass
class DataQualityReport:
    n_maps: int
    n_unique_maps: int
    n_maps_in_duplicate_groups: int
    n_conflicting_duplicate_groups: int
    invalid_value_counts: dict[int, int] = field(default_factory=dict)
    n_maps_with_invalid_values: int = 0
    label_cardinality: dict[int, int] = field(default_factory=dict)

    def to_markdown(self) -> str:
        rows = [
            ("Wafer maps", self.n_maps),
            ("Unique maps", self.n_unique_maps),
            ("Maps in exact-duplicate groups", self.n_maps_in_duplicate_groups),
            ("Duplicate groups with conflicting labels", self.n_conflicting_duplicate_groups),
            ("Undocumented die values (value: pixel count)", self.invalid_value_counts or "none"),
            ("Maps containing undocumented values", self.n_maps_with_invalid_values),
            ("Defects per wafer (count: wafers)", self.label_cardinality),
        ]
        return "| Check | Result |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)


def audit(ds: WaferDataset) -> DataQualityReport:
    keys = map_keys(ds.maps)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    conflicting = sum(1 for g in dup_groups if len({ds.labels[i].tobytes() for i in g}) > 1)

    valid = np.isin(ds.maps, [s.value for s in DieState])
    values, counts = np.unique(ds.maps[~valid], return_counts=True)
    card_vals, card_counts = np.unique(ds.labels.sum(1), return_counts=True)
    return DataQualityReport(
        n_maps=len(ds),
        n_unique_maps=len(groups),
        n_maps_in_duplicate_groups=sum(len(g) for g in dup_groups),
        n_conflicting_duplicate_groups=conflicting,
        invalid_value_counts={int(v): int(c) for v, c in zip(values, counts)},
        n_maps_with_invalid_values=int((~valid).any(axis=(1, 2)).sum()),
        label_cardinality={int(v): int(c) for v, c in zip(card_vals, card_counts)},
    )


def clean(maps: np.ndarray) -> np.ndarray:
    """Map undocumented die values (>2, seen only inside the wafer) to FAIL; return uint8."""
    out = maps.astype(np.uint8, copy=True)
    out[out > DieState.FAIL] = DieState.FAIL
    return out


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def grouped_stratified_split(ds: WaferDataset, fractions=(0.7, 0.15, 0.15), seed: int = 0) -> Split:
    """Split so that exact-duplicate maps never straddle splits, stratified by label combination.

    Duplicate groups are the unit of assignment. Within each label combination, groups are
    shuffled and dealt to train/val/test until each split reaches its target share of maps.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    keys = map_keys(ds.maps)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)

    by_combo: dict[str, list[list[int]]] = defaultdict(list)
    for members in groups.values():
        by_combo[combo_name(ds.labels[members[0]])].append(members)

    parts: list[list[int]] = [[], [], []]
    for combo in sorted(by_combo):
        combo_groups = by_combo[combo]
        order = rng.permutation(len(combo_groups))
        total = sum(len(g) for g in combo_groups)
        targets = np.array(fractions) * total
        filled = np.zeros(3)
        for gi in order:
            g = combo_groups[gi]
            k = int(np.argmax(targets - filled))   # split furthest below its target
            parts[k].extend(g)
            filled[k] += len(g)
    return Split(*(np.sort(np.array(p, dtype=int)) for p in parts))


def load_mixedwm38(path: Path | None = None, download: bool = True) -> WaferDataset:
    path = path or DATA_DIR / "raw" / "MixedWM38.npz"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        import gdown

        path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=GDRIVE_ID, output=str(path), quiet=False)
    z = np.load(path)
    return WaferDataset(z["arr_0"].astype(np.uint8), z["arr_1"].astype(np.uint8))
