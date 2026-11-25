"""Models: an interpretable feature-based baseline and a CNN with uncertainty estimation.

Uncertainty comes from two Monte Carlo-style approximations to a Bayesian posterior:
* Deep ensemble: M independently initialised CNNs; predictive = mean of member probabilities.
* MC dropout: dropout kept active at inference; predictive = mean over T stochastic passes.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from .data import N_CLASSES
from .features import WaferFeatureExtractor


# ----------------------------------------------------------------------------- baseline
class FeatureBaseline:
    """Physics-motivated features + one gradient-boosted tree model per defect type."""

    def __init__(self, max_iter: int = 300, learning_rate: float = 0.1, seed: int = 0):
        self.extractor = WaferFeatureExtractor()
        self.max_iter, self.learning_rate, self.seed = max_iter, learning_rate, seed
        self.models_: list[HistGradientBoostingClassifier | float] = []

    def fit(self, maps: np.ndarray, labels: np.ndarray, features: np.ndarray | None = None) -> FeatureBaseline:
        X = self.extractor.transform(maps) if features is None else features
        self.models_ = []
        for k in range(labels.shape[1]):
            y = labels[:, k].astype(int)
            if y.min() == y.max():               # class absent (or always present) in training
                self.models_.append(float(y[0]))
                continue
            clf = HistGradientBoostingClassifier(max_iter=self.max_iter, learning_rate=self.learning_rate,
                                                 random_state=self.seed)
            self.models_.append(clf.fit(X, y))
        return self

    def predict_proba(self, maps: np.ndarray, features: np.ndarray | None = None) -> np.ndarray:
        X = self.extractor.transform(maps) if features is None else features
        cols = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for m in self.models_]
        return np.stack(cols, axis=1)


# ----------------------------------------------------------------------------- CNN
def one_hot_states(maps: np.ndarray) -> torch.Tensor:
    """(n, H, W) die states {0,1,2} -> (n, 3, H, W) float one-hot (off-wafer / pass / fail)."""
    t = torch.from_numpy(np.asarray(maps, dtype=np.int64))
    return torch.nn.functional.one_hot(t, num_classes=3).permute(0, 3, 1, 2).float()


def augment_dihedral(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random rotation by k*90 degrees and optional flip per sample. Defect labels are invariant
    under these symmetries of the wafer, so this multiplies the effective data 8x."""
    ops = torch.randint(0, 8, (x.shape[0],), generator=generator)
    out = x.clone()
    for op in range(8):
        sel = ops == op
        if not sel.any():
            continue
        xs = torch.rot90(x[sel], k=op % 4, dims=(2, 3))
        out[sel] = torch.flip(xs, dims=(3,)) if op >= 4 else xs
    return out


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class WaferCNN(nn.Module):
    """Compact CNN for 52x52 wafer maps: 3 conv blocks -> global average pool -> dropout -> 8 logits."""

    def __init__(self, width: int = 32, dropout: float = 0.3, n_classes: int = N_CLASSES):
        super().__init__()
        self.features = nn.Sequential(_block(3, width), _block(width, 2 * width), _block(2 * width, 4 * width))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(4 * width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.features(x)).flatten(1)
        return self.head(self.dropout(z))

    @torch.no_grad()
    def mc_dropout_logits(self, x: torch.Tensor, n_samples: int = 20) -> torch.Tensor:
        """(T, n, C) logits with dropout active and BatchNorm frozen (eval statistics)."""
        was_training = self.training
        self.eval()
        self.dropout.train()
        out = torch.stack([self(x) for _ in range(n_samples)])
        self.train(was_training)
        return out


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_logits(model: nn.Module, maps: np.ndarray, device: str = "auto", batch_size: int = 1024) -> np.ndarray:
    dev = resolve_device(device)
    model = model.to(dev).eval()
    outs = [model(one_hot_states(maps[i: i + batch_size]).to(dev)).cpu() for i in range(0, len(maps), batch_size)]
    return torch.cat(outs).numpy()


@torch.no_grad()
def predict_mc_dropout(model: WaferCNN, maps: np.ndarray, n_samples: int = 20, device: str = "auto",
                       batch_size: int = 1024) -> np.ndarray:
    """(T, n, C) logits from MC dropout."""
    dev = resolve_device(device)
    model = model.to(dev)
    outs = [model.mc_dropout_logits(one_hot_states(maps[i: i + batch_size]).to(dev), n_samples).cpu()
            for i in range(0, len(maps), batch_size)]
    return torch.cat(outs, dim=1).numpy()


def train_cnn(train_maps: np.ndarray, train_labels: np.ndarray, val_maps: np.ndarray, val_labels: np.ndarray,
              epochs: int = 30, batch_size: int = 256, lr: float = 2e-3, weight_decay: float = 1e-4,
              seed: int = 0, device: str = "auto", patience: int = 5, augment: bool = True,
              width: int = 32, dropout: float = 0.3, verbose: bool = False) -> tuple[WaferCNN, dict]:
    """Train with AdamW + one-cycle LR, BCE loss, dihedral augmentation; keep the best-val-loss weights."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = resolve_device(device)
    model = WaferCNN(width=width, dropout=dropout).to(dev)
    x_tr, y_tr = one_hot_states(train_maps), torch.as_tensor(train_labels, dtype=torch.float32)
    x_va, y_va = one_hot_states(val_maps).to(dev), torch.as_tensor(val_labels, dtype=torch.float32).to(dev)
    steps = max(1, int(np.ceil(len(x_tr) / batch_size)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    loss_fn = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "seconds": []}
    best, best_state, bad = np.inf, None, 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=gen)
        total = 0.0
        for i in range(steps):
            idx = perm[i * batch_size: (i + 1) * batch_size]
            xb = augment_dihedral(x_tr[idx], gen) if augment else x_tr[idx]
            xb, yb = xb.to(dev), y_tr[idx].to(dev)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = sum(loss_fn(model(x_va[j: j + 1024]), y_va[j: j + 1024]).item() * len(x_va[j: j + 1024])
                      for j in range(0, len(x_va), 1024)) / len(x_va)
        history["train_loss"].append(total / len(x_tr))
        history["val_loss"].append(val)
        history["seconds"].append(time.time() - t0)
        if verbose:
            print(f"  epoch {epoch + 1:2d}  train {total / len(x_tr):.4f}  val {val:.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), history
