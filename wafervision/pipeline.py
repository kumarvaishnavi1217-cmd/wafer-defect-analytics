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


# ----------------------------------------------------------------------------- evaluation
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def _exact(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return ((p >= 0.5) == y.astype(bool)).all(axis=1)


NOISE_RATES = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15)


def stage_evaluate(mc_samples: int = 30, n_boot: int = 1000) -> dict:
    from .data import DEFECT_TYPES, combo_name
    from .evaluation import (
        TemperatureScaler,
        bootstrap_ci,
        coverage_accuracy_curve,
        expected_calibration_error,
        mcnemar_test,
        multilabel_metrics,
    )
    from .models import predict_logits, predict_mc_dropout
    from .uncertainty import add_die_noise, decompose_uncertainty, error_detection_auroc, joint_confidence

    ds = load_clean()
    tr, va, te, feats = load_prepared()
    y_va, y_te = ds.labels[va], ds.labels[te]
    members = load_members()
    M = len(members)
    t0 = time.time()

    # --- raw predictions ------------------------------------------------------------
    base = np.load(MODELS / "baseline_probs.npz")
    L_va = np.stack([predict_logits(m, ds.maps[va]) for m in members])
    L_te = np.stack([predict_logits(m, ds.maps[te]) for m in members])

    # --- temperature scaling, fitted on the validation split only ----------------------
    t_base = TemperatureScaler().fit(_logit(base["val"]), y_va)
    t_single = TemperatureScaler().fit(L_va[0], y_va)
    t_ens = TemperatureScaler().fit(L_va.reshape(-1, L_va.shape[-1]), np.tile(y_va, (M, 1)))
    mc_va = predict_mc_dropout(members[0], ds.maps[va], mc_samples)
    mc_te = predict_mc_dropout(members[0], ds.maps[te], mc_samples)
    t_mc = TemperatureScaler().fit(mc_va.reshape(-1, mc_va.shape[-1]), np.tile(y_va, (mc_samples, 1)))

    raw = {
        "Feature baseline (GBT)": base["test"],
        "CNN (single)": _sigmoid(L_te[0]),
        f"CNN + MC dropout (T={mc_samples})": _sigmoid(mc_te).mean(0),
        f"CNN deep ensemble (M={M})": _sigmoid(L_te).mean(0),
    }
    member_probs = {
        f"CNN + MC dropout (T={mc_samples})": t_mc.transform(mc_te),
        f"CNN deep ensemble (M={M})": t_ens.transform(L_te),
    }
    cal = {
        "Feature baseline (GBT)": t_base.transform(_logit(base["test"])),
        "CNN (single)": t_single.transform(L_te[0]),
        **{k: v.mean(0) for k, v in member_probs.items()},
    }
    temps = {"Feature baseline (GBT)": t_base.temperature, "CNN (single)": t_single.temperature,
             f"CNN + MC dropout (T={mc_samples})": t_mc.temperature, f"CNN deep ensemble (M={M})": t_ens.temperature}
    ens_key = f"CNN deep ensemble (M={M})"

    # --- headline metrics with bootstrap CIs ---------------------------------------
    models = {}
    for name, p in cal.items():
        m = multilabel_metrics(y_te, p)
        em = bootstrap_ci(np.mean, _exact(y_te, p), n_boot=n_boot, seed=SEED)
        mf1 = bootstrap_ci(lambda y, q: multilabel_metrics(y, q)["macro_f1"], y_te, p, n_boot=n_boot // 5, seed=SEED)
        models[name] = {
            "exact_match": em, "macro_f1": mf1, "micro_f1": m["micro_f1"], "hamming_loss": m["hamming_loss"],
            "per_class_f1": dict(zip(DEFECT_TYPES, m["per_class_f1"].round(4).tolist())),
            "ece_raw": expected_calibration_error(y_te, raw[name]),
            "ece_calibrated": expected_calibration_error(y_te, p),
            "temperature": temps[name],
        }

    sig = {
        "ensemble_vs_baseline_p": mcnemar_test(_exact(y_te, cal[ens_key]), _exact(y_te, cal["Feature baseline (GBT)"])),
        "ensemble_vs_single_p": mcnemar_test(_exact(y_te, cal[ens_key]), _exact(y_te, cal["CNN (single)"])),
    }

    # --- breakdowns -----------------------------------------------------------------
    n_def = y_te.sum(1)
    by_card = {name: {int(k): float(_exact(y_te[n_def == k], cal[name][n_def == k]).mean()) for k in np.unique(n_def)}
               for name in ("Feature baseline (GBT)", ens_key)}
    combos = np.array([combo_name(r) for r in y_te])
    ens_ok = _exact(y_te, cal[ens_key])
    per_combo = sorted(((c, float(ens_ok[combos == c].mean()), int((combos == c).sum())) for c in np.unique(combos)),
                       key=lambda t: t[1])

    # --- uncertainty: abstention and error detection -----------------------------------
    unc = {}
    curves = {}
    for name in ("CNN (single)", f"CNN + MC dropout (T={mc_samples})", ens_key, "Feature baseline (GBT)"):
        conf = joint_confidence(cal[name])
        ok = _exact(y_te, cal[name])
        cov, acc = coverage_accuracy_curve(ok, conf)
        curves[name] = (cov, acc)
        entry = {
            "acc_at_coverage_0.90": float(acc[int(0.90 * len(acc)) - 1]),
            "acc_at_coverage_0.95": float(acc[int(0.95 * len(acc)) - 1]),
            "coverage_at_acc_0.99": float(cov[acc >= 0.99].max()) if (acc >= 0.99).any() else 0.0,
            "coverage_at_acc_0.995": float(cov[acc >= 0.995].max()) if (acc >= 0.995).any() else 0.0,
            "auroc_error_vs_1-joint_conf": error_detection_auroc(~ok, 1 - conf),
        }
        if name in member_probs:
            _, total, _alea, epi = decompose_uncertainty(member_probs[name])
            entry["auroc_error_vs_total_entropy"] = error_detection_auroc(~ok, total)
            entry["auroc_error_vs_epistemic"] = error_detection_auroc(~ok, epi)
            entry["mean_epistemic_correct"] = float(epi[ok].mean())
            entry["mean_epistemic_wrong"] = float(epi[~ok].mean()) if (~ok).any() else float("nan")
        unc[name] = entry

    # --- robustness to simulated measurement noise ----------------------------------------
    from .features import WaferFeatureExtractor
    from .models import FeatureBaseline

    base_clf = FeatureBaseline(max_iter=300, seed=SEED).fit(ds.maps[tr], ds.labels[tr], features=feats[tr])
    robust = {"rate": list(NOISE_RATES), "baseline": [], "ensemble": [], "ensemble_epistemic": [],
              "ensemble_abstain_rate_at_clean_99": []}
    clean_conf = joint_confidence(cal[ens_key])
    cov, acc = curves[ens_key]
    k99 = int(cov[acc >= 0.99].max() * len(cov)) if (acc >= 0.99).any() else 1
    threshold = np.sort(clean_conf)[::-1][max(k99 - 1, 0)]   # confidence threshold giving 99% clean accuracy
    extractor = WaferFeatureExtractor()
    for rate in NOISE_RATES:
        noisy = add_die_noise(ds.maps[te], rate, seed=SEED) if rate > 0 else ds.maps[te]
        pb = t_base.transform(_logit(base_clf.predict_proba(None, features=extractor.transform(noisy))))
        Ln = np.stack([predict_logits(m, noisy) for m in members])
        pm = t_ens.transform(Ln)
        mean, _, _, epi = decompose_uncertainty(pm)
        robust["baseline"].append(float(_exact(y_te, pb).mean()))
        robust["ensemble"].append(float(_exact(y_te, mean).mean()))
        robust["ensemble_epistemic"].append(float(epi.mean()))
        robust["ensemble_abstain_rate_at_clean_99"].append(float((joint_confidence(mean) < threshold).mean()))

    out = {
        "n_test": len(te), "ensemble_size": M, "mc_samples": mc_samples,
        "models": models, "significance": sig, "exact_match_by_n_defects": by_card,
        "hardest_combinations_ensemble": per_combo[:6], "uncertainty": unc, "robustness": robust,
        "seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2, default=float))
    np.savez(RESULTS / "eval_arrays.npz", y_te=y_te, te=te,
             **{f"cal_{i}": p for i, p in enumerate(cal.values())},
             **{f"raw_{i}": p for i, p in enumerate(raw.values())},
             names=np.array(list(cal.keys())))
    print(json.dumps({k: v for k, v in out.items() if k in ("models", "significance")}, indent=1, default=float)[:3000])
    return out
