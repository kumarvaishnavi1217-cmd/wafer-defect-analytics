"""Experiment stages. Each stage caches its outputs under results/ so stages can be re-run independently.

  prepare   -> audit + cleaning + leakage-free split + feature matrix
  baseline  -> gradient-boosted trees on physics-motivated features
  cnn       -> deep ensemble of CNNs (M members, different seeds)
  evaluate  -> metrics with CIs, calibration, uncertainty, robustness -> results/results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import WaferDataset, audit, clean, grouped_stratified_split, load_mixedwm38
from .features import WaferFeatureExtractor
from .models import FeatureBaseline, WaferCNN, train_cnn

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
MODELS = RESULTS / "models"

ENSEMBLE_SIZE = 5
CNN_EPOCHS = 12
SEED = 0


def load_clean() -> WaferDataset:
    ds = load_mixedwm38()
    return WaferDataset(clean(ds.maps), ds.labels)


def stage_prepare() -> None:
    raw = load_mixedwm38()
    report = audit(raw)
    ds = WaferDataset(clean(raw.maps), raw.labels)
    split = grouped_stratified_split(ds, fractions=(0.7, 0.15, 0.15), seed=SEED)
    t = time.time()
    feats = WaferFeatureExtractor().transform(ds.maps)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(PROCESSED / "split_features.npz", train=split.train, val=split.val, test=split.test, features=feats)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_quality.json").write_text(json.dumps(report.__dict__, indent=2))
    (RESULTS / "data_quality.md").write_text(report.to_markdown() + "\n")
    print(report.to_markdown())
    print(f"split train/val/test = {len(split.train)}/{len(split.val)}/{len(split.test)}; "
          f"features {feats.shape} in {time.time() - t:.0f}s", flush=True)


def load_prepared():
    z = np.load(PROCESSED / "split_features.npz")
    return z["train"], z["val"], z["test"], z["features"]


def stage_baseline() -> None:
    ds = load_clean()
    tr, va, te, feats = load_prepared()
    t = time.time()
    clf = FeatureBaseline(max_iter=300, seed=SEED).fit(ds.maps[tr], ds.labels[tr], features=feats[tr])
    probs = {name: clf.predict_proba(None, features=feats[idx]) for name, idx in (("val", va), ("test", te))}
    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez(MODELS / "baseline_probs.npz", **probs)
    print(f"baseline trained in {time.time() - t:.0f}s", flush=True)


def stage_cnn(ensemble_size: int = ENSEMBLE_SIZE, epochs: int = CNN_EPOCHS) -> None:
    ds = load_clean()
    tr, va, _, _ = load_prepared()
    MODELS.mkdir(parents=True, exist_ok=True)
    for m in range(ensemble_size):
        path = MODELS / f"cnn_member{m}.pt"
        if path.exists():
            print(f"member {m}: exists, skipping", flush=True)
            continue
        print(f"member {m}: training (seed {SEED + m})", flush=True)
        model, hist = train_cnn(ds.maps[tr], ds.labels[tr], ds.maps[va], ds.labels[va], epochs=epochs,
                                seed=SEED + m, patience=4, verbose=True)
        torch.save(model.state_dict(), path)
        path.with_suffix(".json").write_text(json.dumps(hist, indent=2))


def load_members() -> list[WaferCNN]:
    members = []
    for path in sorted(MODELS.glob("cnn_member*.pt")):
        model = WaferCNN()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        members.append(model.eval())
    return members
