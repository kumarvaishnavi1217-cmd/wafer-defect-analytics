import numpy as np
import torch

from wafervision.models import FeatureBaseline, WaferCNN, augment_dihedral, one_hot_states, train_cnn

from .conftest import wafer_disk, with_center_defect, with_edge_ring


def _tiny_dataset(n=64, seed=0):
    rng = np.random.default_rng(seed)
    maps, labels = [], []
    for i in range(n):
        if i % 2:
            maps.append(with_center_defect(wafer_disk(), radius=rng.uniform(4, 8)))
            labels.append(np.eye(8)[0])
        else:
            maps.append(with_edge_ring(wafer_disk(), width=rng.uniform(2, 4)))
            labels.append(np.eye(8)[3])
    return np.stack(maps).astype(np.uint8), np.stack(labels).astype(np.float32)


def test_one_hot_states():
    x = one_hot_states(np.array([[[0, 1], [2, 1]]], dtype=np.uint8))
    assert x.shape == (1, 3, 2, 2)
    assert torch.equal(x.sum(1), torch.ones(1, 2, 2))
    assert x[0, 2, 1, 0] == 1   # FAIL channel


def test_dihedral_augmentation_preserves_die_counts():
    maps, _ = _tiny_dataset(8)
    x = one_hot_states(maps)
    g = torch.Generator().manual_seed(0)
    xa = augment_dihedral(x, generator=g)
    assert xa.shape == x.shape
    torch.testing.assert_close(xa.sum(dim=(2, 3)), x.sum(dim=(2, 3)))   # same number of pass/fail dies


def test_cnn_output_shape_and_mc_dropout_variation():
    model = WaferCNN(dropout=0.5)
    x = one_hot_states(_tiny_dataset(4)[0])
    model.eval()
    assert model(x).shape == (4, 8)
    torch.testing.assert_close(model(x), model(x))                    # deterministic in eval mode
    samples = model.mc_dropout_logits(x, n_samples=5)
    assert samples.shape == (5, 4, 8)
    assert samples.std(0).sum() > 0                                     # dropout active while sampling
    assert not model.training                                           # model restored to eval mode


def test_cnn_learns_separable_patterns():
    maps, labels = _tiny_dataset(64)
    model, history = train_cnn(maps, labels, maps, labels, epochs=8, batch_size=16, seed=0, device="cpu", patience=8)
    assert history["val_loss"][-1] < history["val_loss"][0]
    with torch.no_grad():
        probs = torch.sigmoid(model.eval()(one_hot_states(maps))).numpy()
    assert ((probs > 0.5) == labels.astype(bool)).all(axis=1).mean() > 0.9


def test_feature_baseline_fits_and_predicts_probabilities():
    maps, labels = _tiny_dataset(80)
    clf = FeatureBaseline(max_iter=50).fit(maps, labels)
    p = clf.predict_proba(maps)
    assert p.shape == (80, 8) and ((p >= 0) & (p <= 1)).all()
    assert ((p > 0.5) == labels.astype(bool)).all(axis=1).mean() > 0.95
    assert np.allclose(p[:, 5], 0)   # a class never seen in training gets probability 0
