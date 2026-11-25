import numpy as np

from wafervision.features import WaferFeatureExtractor, cluster_shape, fail_rate, radial_profile, spatial_clustering

from .conftest import wafer_disk, with_center_defect, with_edge_ring, with_random, with_scratch


def test_fail_rate_ignores_off_wafer_dies():
    w = wafer_disk()
    assert fail_rate(w) == 0.0
    w2 = w.copy()
    on = np.argwhere(w2 > 0)
    for y, x in on[: len(on) // 4]:
        w2[y, x] = 2
    assert abs(fail_rate(w2) - 0.25) < 0.01


def test_radial_profile_localises_center_and_edge_ring():
    center = radial_profile(with_center_defect(wafer_disk()), n_rings=5)
    ring = radial_profile(with_edge_ring(wafer_disk()), n_rings=5)
    assert center.shape == (5,) and ring.shape == (5,)
    assert np.argmax(center) == 0 and center[-1] == 0
    assert np.argmax(ring) == 4 and ring[0] == 0


def test_cluster_shape_separates_scratch_from_blob():
    scratch = cluster_shape(with_scratch(wafer_disk()))
    blob = cluster_shape(with_center_defect(wafer_disk()))
    assert scratch["elongation"] > 5 * blob["elongation"]
    assert blob["largest_cluster_frac"] > 0.9   # one compact cluster holds all failures
    assert cluster_shape(wafer_disk())["largest_cluster_frac"] == 0.0   # no failures: well-defined zeros


def test_spatial_clustering_random_vs_systematic():
    random = spatial_clustering(with_random(wafer_disk(), p=0.15))
    systematic = spatial_clustering(with_center_defect(wafer_disk(), radius=9))
    assert systematic > 3 * random
    assert abs(random - 1.0) < 0.35   # random failures ~ independent -> ratio near 1


def test_extractor_shape_names_and_determinism():
    maps = np.stack([wafer_disk(), with_scratch(wafer_disk()), with_edge_ring(wafer_disk())])
    fx = WaferFeatureExtractor(n_rings=5, n_sectors=8)
    f1, f2 = fx.transform(maps), fx.transform(maps)
    assert f1.shape == (3, len(fx.feature_names))
    assert len(set(fx.feature_names)) == len(fx.feature_names)
    np.testing.assert_array_equal(f1, f2)
    assert np.isfinite(f1).all()
