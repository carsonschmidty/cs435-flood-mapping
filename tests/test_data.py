import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from floodmap.data import HAND_DIR, SPLIT_DIR, WEAK_DIR, ChipReader, chip_event, split_chips, valid_mask, weak_chips
from floodmap.normalize import STATS_PATH, BandStats, NormStats, compute_stats


def write_tif(path, array):
    """Write a (bands, height, width) array as a small georeferenced GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bands, height, width = array.shape
    profile = {"driver": "GTiff", "count": bands, "height": height, "width": width, "dtype": array.dtype,
               "crs": "EPSG:4326", "transform": from_origin(0.0, 1.0, 0.0001, 0.0001)}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array)


@pytest.fixture
def root(tmp_path):
    """A data root holding one hand-labeled chip, laid out like the public bucket."""
    rng = np.random.default_rng(0)
    s1 = rng.normal(-12, 4, size=(2, 8, 8)).astype(np.float32)
    s1[0, 0, 0] = np.nan  # missing radar
    label = np.zeros((1, 8, 8), dtype=np.int16)
    label[0, :2] = 1
    label[0, 7] = -1  # unlabeled row
    permanent = np.zeros((1, 8, 8), dtype=np.uint8)
    permanent[0, 0, :4] = 1
    hand = tmp_path / HAND_DIR
    write_tif(hand / "S1Hand" / "Ghana_1_S1Hand.tif", s1)
    write_tif(hand / "S2Hand" / "Ghana_1_S2Hand.tif", rng.integers(1, 3000, size=(13, 8, 8)).astype(np.int16))
    write_tif(hand / "LabelHand" / "Ghana_1_LabelHand.tif", label)
    write_tif(hand / "JRCWaterHand" / "Ghana_1_JRCWaterHand.tif", permanent)
    splits = tmp_path / SPLIT_DIR
    splits.mkdir(parents=True)
    (splits / "flood_train_data.csv").write_text("Ghana_1_S1Hand.tif,Ghana_1_LabelHand.tif\n")
    return tmp_path


def test_chip_event_is_the_part_before_the_first_underscore():
    assert chip_event("Sri-Lanka_101973") == "Sri-Lanka"
    assert chip_event("Ghana_5079") == "Ghana"


def test_split_file_gives_chip_ids(root):
    assert split_chips("train", root) == ["Ghana_1"]


def test_reader_returns_the_documented_shapes_and_types(root):
    reader = ChipReader(root)
    s1, s2, label = reader.s1("Ghana_1"), reader.s2("Ghana_1"), reader.label("Ghana_1")
    assert s1.shape == (2, 8, 8) and s1.dtype == np.float32 and np.isnan(s1[0, 0, 0])
    assert s2.shape == (13, 8, 8) and s2.dtype == np.float32
    assert label.shape == (8, 8) and label.dtype == np.int8 and set(np.unique(label)) == {-1, 0, 1}
    permanent = reader.permanent_water("Ghana_1")
    assert permanent.dtype == bool and permanent.sum() == 4
    with pytest.raises(ValueError):
        ChipReader(root, weak=True).permanent_water("Ghana_1")


def test_valid_pixels_have_a_label_and_both_radar_bands(root):
    reader = ChipReader(root)
    valid = valid_mask(reader.label("Ghana_1"), reader.s1("Ghana_1"))
    assert not valid[0, 0]  # radar missing
    assert not valid[7].any()  # unlabeled
    assert valid.sum() == 64 - 8 - 1


def test_weak_chips_leave_out_the_held_out_event(tmp_path):
    folder = tmp_path / WEAK_DIR / "S1Weak"
    folder.mkdir(parents=True)
    for chip in ("Bolivia_7", "Ghana_3", "Colombia_9"):
        (folder / f"{chip}_S1Weak.tif").touch()
    assert weak_chips(tmp_path) == ["Colombia_9", "Ghana_3"]
    assert "Bolivia_7" in weak_chips(tmp_path, exclude_events=())


def test_band_stats_clip_then_standardize():
    rng = np.random.default_rng(1)
    samples = rng.normal(-10, 4, size=(2, 50_000))
    stats = BandStats.fit(samples)
    assert np.all(stats.lo < stats.mean) and np.all(stats.mean < stats.hi)

    x = np.stack([np.full((2, 2), -500.0), np.full((2, 2), 500.0)]).astype(np.float32)
    np.testing.assert_allclose(stats.clip(x)[0], stats.lo[0])
    np.testing.assert_allclose(stats.clip(x)[1], stats.hi[1])
    standardized = stats.standardize(samples.reshape(2, 250, 200))
    assert abs(standardized.mean()) < 0.01 and standardized.std() == pytest.approx(1.0, abs=0.01)
    assert np.isnan(stats.clip(np.full((2, 1, 1), np.nan))).all()  # missing stays missing


def test_stats_are_fitted_on_valid_pixels_and_survive_a_round_trip(root, tmp_path):
    stats = compute_stats(["Ghana_1"], ChipReader(root), pixels_per_chip=1000)
    assert np.isfinite(stats.s1.mean).all() and stats.s2.mean.shape == (13,)

    path = tmp_path / "stats.json"
    stats.save(path, chips=1)
    loaded = NormStats.load(path)
    np.testing.assert_allclose(loaded.s1.lo, stats.s1.lo)
    np.testing.assert_allclose(loaded.s2.std, stats.s2.std)


def test_committed_statistics_cover_both_sensors():
    stats = NormStats.load(STATS_PATH)
    assert stats.s1.mean.shape == (2,) and stats.s2.mean.shape == (13,)
    assert np.all(stats.s1.lo < stats.s1.hi) and np.all(stats.s1.std > 0)
    # Backscatter is in dB: water is dark, so both bands average well below zero.
    assert np.all(stats.s1.mean < -5)
