import numpy as np
import pytest

from floodmap.columns import feature_names
from floodmap.data import S2_BANDS
from floodmap.features import (
    CIRRUS_CLOUD_CUTOFF, VISIBLE_CLOUD_CUTOFF, cloud_mask, normalized_difference, pixel_features, windowed_mean_std,
)
from floodmap.normalize import BandStats, NormStats


def make_stats() -> NormStats:
    s1 = BandStats(lo=np.array([-30.0, -35.0]), hi=np.array([0.0, -5.0]), mean=np.array([-10.0, -17.0]), std=np.array([4.0, 5.0]))
    s2 = BandStats(lo=np.zeros(13), hi=np.full(13, 5000.0), mean=np.full(13, 1500.0), std=np.full(13, 800.0))
    return NormStats(s1, s2)


def test_windowed_stats_match_a_direct_computation():
    rng = np.random.default_rng(0)
    band = rng.normal(size=(12, 12)).astype(np.float32)
    mean, std = windowed_mean_std(band, 3)
    interior = band[4:7, 6:9]
    assert mean[5, 7] == pytest.approx(interior.mean(), abs=1e-5)
    assert std[5, 7] == pytest.approx(interior.std(), abs=1e-5)
    # At a corner the window holds only the four pixels inside the chip.
    assert mean[0, 0] == pytest.approx(band[:2, :2].mean(), abs=1e-5)


def test_windowed_stats_skip_missing_pixels():
    band = np.ones((8, 8), dtype=np.float32)
    band[3, 3] = np.nan
    band[5:, 5:] = np.nan
    mean, std = windowed_mean_std(band, 3)
    assert mean[3, 3] == pytest.approx(1.0)  # its eight neighbors are present
    assert std[3, 3] == pytest.approx(0.0)
    assert np.isnan(mean[7, 7]) and np.isnan(std[7, 7])  # nothing in the window


def test_pixel_features_shape_order_and_clipping():
    rng = np.random.default_rng(1)
    s1 = rng.normal(-12, 5, size=(2, 16, 16)).astype(np.float32)
    s1[0, 0, 0] = -80.0  # far below the clip range
    s2 = rng.uniform(0, 800, size=(13, 16, 16)).astype(np.float32)
    stats = make_stats()

    radar_only = pixel_features(s1, stats)
    assert radar_only.shape == (len(feature_names()), 16, 16)
    assert radar_only[0, 0, 0] == pytest.approx(-30.0)
    names = feature_names()
    np.testing.assert_allclose(radar_only[names.index("vv_minus_vh")], radar_only[0] - radar_only[1], rtol=1e-6)

    with_optical = pixel_features(s1, stats, s2)
    assert with_optical.shape[0] == len(feature_names(optical=True)) == 13
    ndwi = with_optical[feature_names(optical=True).index("ndwi")]
    np.testing.assert_allclose(ndwi, (s2[2] - s2[7]) / (s2[2] + s2[7]), rtol=1e-5)


def test_normalized_difference_is_nan_on_zero_denominator():
    out = normalized_difference(np.array([0.0, 3.0]), np.array([0.0, 1.0]))
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.5)


def test_cloud_flag_masks_optical_indices_but_keeps_radar_features():
    visible = [S2_BANDS.index(name) for name in ("B2", "B3", "B4")]
    cirrus = S2_BANDS.index("B10")
    s2 = np.full((13, 1, 6), 500, dtype=np.float32)
    s2[visible, 0, 1] = VISIBLE_CLOUD_CUTOFF
    s2[cirrus, 0, 2] = CIRRUS_CLOUD_CUTOFF
    s2[visible, 0, 3] = VISIBLE_CLOUD_CUTOFF - 1
    s2[cirrus, 0, 3] = CIRRUS_CLOUD_CUTOFF - 1
    s2[visible[0], 0, 4] = VISIBLE_CLOUD_CUTOFF
    s2[cirrus, 0, 4] = np.inf
    s2[:, 0, 5] = 0

    np.testing.assert_array_equal(cloud_mask(s2), [[False, True, True, False, False, False]])
    s1 = np.full((2, 1, 6), -15, dtype=np.float32)
    stats = make_stats()
    features = pixel_features(s1, stats, s2)
    np.testing.assert_array_equal(np.isnan(features[-2:]), [[[False, True, True, False, False, True]]] * 2)
    np.testing.assert_array_equal(features[:-2], pixel_features(s1, stats))
