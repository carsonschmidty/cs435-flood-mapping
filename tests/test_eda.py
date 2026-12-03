import json
import sys

import numpy as np
import pandas as pd
import pytest

from floodmap.data import HAND_DIR, SPLIT_DIR
from floodmap.eda import (
    BandHistogram, ClassHistograms, add_rates, best_threshold, bin_edges, chip_counts, edge_index, otsu_threshold,
    overlap, score_threshold, total_counts,
)
from tests.test_data import write_tif


def small_chip():
    """4 x 4 chip: an unlabeled row, a radar gap on a labeled pixel and one on an unlabeled pixel."""
    label = np.array([[1, 1, 0, 0],
                      [1, 0, 0, 0],
                      [0, 0, 0, 1],
                      [-1, -1, -1, -1]], dtype=np.int8)
    s1 = np.full((2, 4, 4), -10.0, dtype=np.float32)
    s1[:, label == 1] = -25.0
    s1[1, 2, 2] = np.nan  # labeled, VH missing
    s1[0, 3, 0] = np.nan  # unlabeled and VV missing: counted once, as unlabeled
    return label, s1


def test_chip_counts_keep_every_pixel_in_the_no_data_denominator():
    label, s1 = small_chip()
    row = chip_counts("Ghana_1", label, s1)
    assert row["event"] == "Ghana"
    assert (row["pixels"], row["unlabeled"], row["radar_missing"], row["radar_missing_labeled"]) == (16, 4, 2, 1)
    assert (row["invalid"], row["valid"], row["water"], row["not_water"]) == (5, 11, 4, 7)
    rates = add_rates(row)
    assert rates["nodata_frac"] == pytest.approx(5 / 16)  # not 5 / 11
    assert rates["water_frac"] == pytest.approx(4 / 11)
    assert rates["unlabeled_frac"] + rates["radar_missing_labeled_frac"] == pytest.approx(rates["nodata_frac"])


def test_chip_counts_refuse_unknown_labels_and_mismatched_shapes():
    label, s1 = small_chip()
    label[0, 0] = 2
    with pytest.raises(ValueError, match="label values"):
        chip_counts("Ghana_1", label, s1)
    with pytest.raises(ValueError, match="differ in size"):
        chip_counts("Ghana_1", np.zeros((3, 3), dtype=np.int8), s1)


def test_chip_without_valid_pixels_has_no_water_share_but_a_no_data_rate():
    label = np.full((2, 2), -1, dtype=np.int8)
    rates = add_rates(chip_counts("Ghana_2", label, np.zeros((2, 2, 2), dtype=np.float32)))
    assert np.isnan(rates["water_frac"]) and rates["nodata_frac"] == 1.0
    totals = total_counts([chip_counts("Ghana_2", label, np.zeros((2, 2, 2), np.float32)),
                           chip_counts("Ghana_1", *small_chip())])
    assert (totals["chips"], totals["chips_without_valid"], totals["pixels"], totals["valid"]) == (2, 1, 20, 11)


def test_histogram_counts_out_of_range_values_and_keeps_exact_moments():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(-15, 5, 10_000), [-80.0, 25.0, 30.0]])
    hist = BandHistogram(bin_edges())
    hist.add(values[:5000])
    other = BandHistogram(bin_edges())
    other.add(values[5000:])
    hist.merge(other)
    assert (hist.n, hist.below, hist.above) == (values.size, 1, 2)
    assert hist.counts.sum() + hist.below + hist.above == values.size
    assert hist.mean == pytest.approx(values.mean()) and hist.std == pytest.approx(values.std())
    assert (hist.lo, hist.hi) == (-80.0, 30.0)
    for q in (0.05, 0.5, 0.95):
        assert abs(hist.quantile(q) - np.quantile(values, q)) <= 0.1  # one bin
    with pytest.raises(ValueError, match="finite"):
        hist.add(np.array([np.nan]))


def test_class_histograms_use_raw_values_of_valid_pixels_only():
    label, s1 = small_chip()
    hists = ClassHistograms()
    hists.add_chip(label, s1)
    assert hists.hist["vv", "water"].n == 4 and hists.hist["vv", "not_water"].n == 7
    assert hists.hist["vh", "water"].mean == pytest.approx(-25.0)
    assert hists.hist["vh", "not_water"].mean == pytest.approx(-10.0)


def test_thresholds_match_a_brute_force_count():
    rng = np.random.default_rng(1)
    water_values, dry_values = rng.normal(-22, 3, 2_000), rng.normal(-10, 3, 20_000)
    water, dry = BandHistogram(bin_edges()), BandHistogram(bin_edges())
    water.add(water_values)
    dry.add(dry_values)
    best = best_threshold(water, dry)
    # Brute force over every bin edge, from the raw values.
    edges = bin_edges()
    ious = [((water_values < t).sum()) / ((water_values < t).sum() + (dry_values < t).sum() + (water_values >= t).sum())
            for t in edges]
    assert best.iou == pytest.approx(max(ious))
    assert best.threshold_db == pytest.approx(edges[int(np.argmax(ious))])
    fixed = score_threshold(water, dry, edge_index(edges, -16.0))
    assert fixed.recall == pytest.approx((water_values < -16).mean())
    assert fixed.precision == pytest.approx((water_values < -16).sum() / ((water_values < -16).sum() + (dry_values < -16).sum()))
    assert -22 < otsu_threshold(water, dry) < -10
    assert 0 < overlap(water, dry) < 0.2
    with pytest.raises(ValueError, match="bin edge"):
        edge_index(edges, -16.05)


def test_separate_classes_have_no_overlap_and_a_perfect_cut():
    water, dry = BandHistogram(bin_edges()), BandHistogram(bin_edges())
    water.add(np.full(10, -30.0))
    dry.add(np.full(10, -5.0))
    assert overlap(water, dry) == 0.0
    assert best_threshold(water, dry).iou == 1.0


@pytest.fixture
def root(tmp_path):
    """Two train chips and one valid chip on disk, laid out like the public bucket.

    Valid water is brighter (-15 dB) than train water (-25 dB), so a cut tuned
    on valid would differ from the one chosen on train.
    """
    label, s1 = small_chip()
    valid_s1 = np.where(s1 == -25.0, np.float32(-15.0), s1)
    hand = tmp_path / HAND_DIR
    for chip in ("Ghana_1", "Spain_2", "Spain_3"):
        write_tif(hand / "S1Hand" / f"{chip}_S1Hand.tif", valid_s1 if chip == "Spain_3" else s1)
        write_tif(hand / "LabelHand" / f"{chip}_LabelHand.tif", label[None].astype(np.int16))
    splits = tmp_path / SPLIT_DIR
    splits.mkdir(parents=True)
    (splits / "flood_train_data.csv").write_text("Ghana_1_S1Hand.tif,x\nSpain_2_S1Hand.tif,x\n")
    (splits / "flood_valid_data.csv").write_text("Spain_3_S1Hand.tif,x\n")
    return tmp_path


def test_scripts_write_counts_and_figures(root, tmp_path, monkeypatch):
    from scripts import eda_counts

    reference = {"format": "floodmap-pixel-stats/1", "provenance": {"source_commit": "abc"}, "splits": {
        "train": {"per_chip": [{"chip_id": "Ghana_1", "rows": 11, "water": 4}, {"chip_id": "Spain_2", "rows": 11, "water": 4}]},
        "valid": {"per_chip": [{"chip_id": "Spain_3", "rows": 11, "water": 3}]}}}
    a8 = tmp_path / "a8.json"
    a8.write_text(json.dumps(reference))
    out = tmp_path / "eda"
    monkeypatch.setattr(sys, "argv", ["eda_counts.py", "--root", str(root), "--out", str(out), "--a8-reference", str(a8)])
    assert eda_counts.main() == 1  # Spain_3's water count disagrees on purpose

    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["a8_cross_check"]["chips_matched"] == 2
    assert provenance["a8_cross_check"]["mismatches"] == ["valid/Spain_3: valid 11 vs 11, water 4 vs 3"]
    splits = pd.read_csv(out / "b1_splits.csv").set_index("split")
    assert splits.loc["train", "pixels"] == 32 and splits.loc["train", "invalid"] == 10
    assert splits.loc["train", "nodata_frac"] == pytest.approx(10 / 32)
    events = pd.read_csv(out / "b1_events.csv")
    assert set(zip(events.split, events.event)) == {("train", "Ghana"), ("train", "Spain"), ("valid", "Spain")}
    hist = pd.read_csv(out / "b2_histograms.csv")
    assert hist[(hist.split == "train") & (hist["class"] == "water") & (hist.band == "vv")].pixels.sum() == 8
    thresholds = pd.read_csv(out / "b2_thresholds.csv")
    assert set(thresholds.scored_on) == {"train", "valid"}
    # Each cut is chosen once, on train, and valid is scored at that same cut without retuning:
    # every train-chosen cut lies below -15 dB, so the brighter valid water is all missed.
    assert (thresholds.groupby(["band", "rule"]).threshold_db.nunique() == 1).all()
    best = thresholds[thresholds.rule == "best_iou_on_train"].set_index(["band", "scored_on"])
    assert (best.xs("train", level="scored_on").iou == 1).all()
    assert (best.xs("valid", level="scored_on").iou == 0).all()

    pytest.importorskip("matplotlib")
    from scripts import plot_eda

    figures = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["plot_eda.py", "--data", str(out), "--out", str(figures)])
    plot_eda.main()
    assert {p.name for p in figures.glob("*.png")} == {
        "b1_water_share_by_event.png", "b1_nodata_rate_by_event.png",
        "b2_vv_by_class.png", "b2_vh_by_class.png", "b2_backscatter_by_class.png"}


def test_counts_script_refuses_held_out_splits(monkeypatch):
    from scripts import eda_counts

    for split in ("test", "bolivia"):
        monkeypatch.setattr(sys, "argv", ["eda_counts.py", "--splits", "train", split])
        with pytest.raises(SystemExit):
            eda_counts.main()


def test_counts_script_runs_from_a_git_archive_without_git(root, tmp_path, monkeypatch):
    """A `git archive` deployment has no .git, only SOURCE_COMMIT; provenance takes the commit from it."""
    from scripts import eda_counts

    deployed = tmp_path / "cs435-eda"  # outside any repository
    deployed.mkdir()
    (deployed / "SOURCE_COMMIT").write_text("b66a74c32788a46f132d4fbcb45dc2b109555c9c\n")
    monkeypatch.setattr(eda_counts, "REPO", deployed)
    out = tmp_path / "eda"
    monkeypatch.setattr(sys, "argv", ["eda_counts.py", "--root", str(root), "--out", str(out)])
    assert eda_counts.main() == 0
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["source_commit"] == "b66a74c32788a46f132d4fbcb45dc2b109555c9c"
    assert provenance["source_dirty"] is None  # edits to an archive cannot be detected

    (deployed / "SOURCE_COMMIT").unlink()  # neither git nor a marker: still runs, version unrecorded
    assert eda_counts.main() == 0
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["source_commit"] is None and provenance["source_dirty"] is None
