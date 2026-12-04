import json

import numpy as np
import pandas as pd
import pytest

from floodmap.data import HAND_DIR, SPLIT_DIR, SPLIT_FILES
from scripts.score_otsu import main
from tests.test_data import write_tif


def write_split(root, split, chips):
    path = root / SPLIT_DIR / SPLIT_FILES[split]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{chip}_S1Hand.tif,{chip}_LabelHand.tif\n" for chip in chips))


def write_chip(root, chip, hand, otsu, missing_radar=None):
    radar = np.full((2, 1, len(hand)), -15, dtype=np.float32)
    if missing_radar is not None:
        radar[0, 0, missing_radar] = np.nan
    for kind, image in {
        "S1Hand": radar,
        "LabelHand": np.array([[hand]], dtype=np.int16),
        "S1OtsuLabelHand": np.array([[otsu]], dtype=np.int16),
        "JRCWaterHand": np.zeros((1, 1, len(hand)), dtype=np.int16),
    }.items():
        write_tif(root / HAND_DIR / kind / f"{chip}_{kind}.tif", image)


def test_scores_only_development_splits_and_pools_events(tmp_path, monkeypatch):
    root, out = tmp_path / "data", tmp_path / "out"
    write_split(root, "train", ["Ghana_1", "Ghana_2", "India_1"])
    write_split(root, "valid", ["Spain_1"])
    write_chip(root, "Ghana_1", [1, 1, 0, 0, -1, 1], [1, -1, 1, 0, 1, 1], missing_radar=5)
    write_chip(root, "Ghana_2", [0, 0], [1, 0])
    write_chip(root, "India_1", [-1], [1])
    write_chip(root, "Spain_1", [0, 0], [0, -1])
    monkeypatch.setattr("sys.argv", ["score_otsu.py", "--root", str(root), "--out", str(out)])
    main()

    events = pd.read_csv(out / "b4_otsu_by_event.csv").set_index(["split", "event"])
    ghana = events.loc["train", "Ghana"]
    assert ghana[["chips", "valid_pixels", "tp", "fp", "fn", "tn"]].tolist() == [2, 6, 1, 2, 1, 2]
    assert ghana[["iou", "precision", "recall"]].tolist() == pytest.approx([0.25, 1 / 3, 0.5])
    india = events.loc["train", "India"]
    assert india.valid_pixels == 0
    assert india[["iou", "precision", "recall"]].isna().all()
    spain = events.loc["valid", "Spain"]
    assert spain.valid_pixels == spain.tn == 2
    assert spain[["iou", "precision", "recall"]].isna().all()

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["valid"]["valid_pixels"] == 2
    assert "threshold_sweep" not in metrics["valid"]
    assert pd.read_csv(out / "chips_valid.csv").chip_id.tolist() == ["Spain_1"]
    assert pd.read_csv(out / "chips_train.csv").chip_id.tolist() == ["Ghana_1", "Ghana_2", "India_1"]


@pytest.mark.parametrize(("train", "valid", "message"), [
    ("Bolivia_1", "Spain_1", "held-out|bolivia"),
    ("Ghana_1", "Ghana_1", "more than once"),
])
def test_rejects_heldout_or_duplicate_chips_before_raster_access(tmp_path, monkeypatch, train, valid, message):
    write_split(tmp_path, "train", [train])
    write_split(tmp_path, "valid", [valid])
    monkeypatch.setattr("sys.argv", ["score_otsu.py", "--root", str(tmp_path)])
    with pytest.raises(ValueError, match=message):
        main()


def test_explicit_test_mode_scores_only_test_rasters(tmp_path, monkeypatch):
    root, out = tmp_path / "data", tmp_path / "out"
    write_split(root, "train", ["Ghana_1"])
    write_split(root, "valid", ["Ghana_2"])
    write_split(root, "test", ["Ghana_3"])
    write_chip(root, "Ghana_3", [1, 1, 0, 0, -1], [1, -1, 1, 0, 1])
    monkeypatch.setattr("sys.argv", ["score_otsu.py", "--root", str(root), "--out", str(out), "--test"])
    main()
    metrics = json.loads((out / "metrics.json").read_text())
    assert "valid" not in metrics and "bolivia" not in metrics
    assert metrics["test"]["threshold"] == 0.5
    assert [metrics["test"][k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 1]
    assert metrics["test"]["iou"] == pytest.approx(1 / 3)
    assert pd.read_csv(out / "chips_test.csv").chip_id.tolist() == ["Ghana_3"]
    assert pd.read_csv(out / "otsu_test_by_event.csv").valid_pixels.tolist() == [4]


def test_explicit_test_mode_rejects_overlap(tmp_path, monkeypatch):
    for split, chip in (("train", "Ghana_1"), ("valid", "Ghana_2"), ("test", "Ghana_1")):
        write_split(tmp_path, split, [chip])
    monkeypatch.setattr("sys.argv", ["score_otsu.py", "--root", str(tmp_path), "--test"])
    with pytest.raises(ValueError, match="more than once"):
        main()
