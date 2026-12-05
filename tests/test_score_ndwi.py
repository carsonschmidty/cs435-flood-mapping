import json

import numpy as np
import pandas as pd
import pytest

from floodmap.data import HAND_DIR, S2_BANDS
from scripts.score_ndwi import main
from tests.test_data import write_tif
from tests.test_score_otsu import write_split


def write_chip(root, chip, hand, green, nir, missing_radar=None):
    """One-row chip. NDWI of a pixel is (green - nir) / (green + nir)."""
    radar = np.full((2, 1, len(hand)), -15, dtype=np.float32)
    if missing_radar is not None:
        radar[0, 0, missing_radar] = np.nan
    optical = np.zeros((len(S2_BANDS), 1, len(hand)), dtype=np.float32)
    optical[S2_BANDS.index("B3"), 0] = green
    optical[S2_BANDS.index("B8"), 0] = nir
    for kind, image in {
        "S1Hand": radar,
        "S2Hand": optical,
        "LabelHand": np.array([[hand]], dtype=np.int16),
        "JRCWaterHand": np.zeros((1, 1, len(hand)), dtype=np.int16),
    }.items():
        write_tif(root / HAND_DIR / kind / f"{chip}_{kind}.tif", image)


def test_cutoff_comes_from_train_and_is_applied_to_valid(tmp_path, monkeypatch):
    root, out = tmp_path / "data", tmp_path / "out"
    write_split(root, "train", ["Ghana_1"])
    write_split(root, "valid", ["Spain_1"])
    # Train NDWI: 0.6, 0.25, -0.25, -0.6. Water is the two highest, so any cutoff in (-0.25, 0.25] is perfect.
    write_chip(root, "Ghana_1", [1, 1, 0, 0], green=[800, 625, 375, 200], nir=[200, 375, 625, 800])
    # Valid NDWI: 0.6, -0.6, 0.6, undefined, then an unlabeled pixel and one without radar.
    write_chip(root, "Spain_1", [1, 1, 0, 1, -1, 1], green=[800, 200, 800, 0, 800, 800], nir=[200, 800, 200, 0, 200, 200],
               missing_radar=5)
    monkeypatch.setattr("sys.argv", ["score_ndwi.py", "--root", str(root), "--out", str(out)])
    main()

    metrics = json.loads((out / "metrics.json").read_text())
    cutoff = metrics["cutoffs"]["train_selected"]
    assert -0.25 < cutoff <= 0.25
    assert metrics["train"]["at_train_cutoff"]["iou"] == 1.0

    valid = metrics["valid"]
    assert valid["valid_pixels"] == 4 and valid["undefined_pixels"] == 1
    assert valid["at_train_cutoff"]["cutoff"] == cutoff
    # The undefined pixel is water and counts as dry: one hit, one false alarm, two misses.
    assert [valid["at_train_cutoff"][k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 2, 0]
    assert valid["at_train_cutoff"]["iou"] == pytest.approx(0.25)
    assert valid["at_standard_cutoff"]["iou"] == pytest.approx(0.25)

    events = pd.read_csv(out / "ndwi_by_event.csv").set_index(["split", "event"])
    assert events.loc[("valid", "Spain"), ["chips", "valid_pixels", "tp"]].tolist() == [1, 4, 1]
    assert "mean_entropy" not in pd.read_csv(out / "chips_valid.csv").columns


def test_rejects_heldout_chips_before_raster_access(tmp_path, monkeypatch):
    write_split(tmp_path, "train", ["Bolivia_1"])
    write_split(tmp_path, "valid", ["Spain_1"])
    monkeypatch.setattr("sys.argv", ["score_ndwi.py", "--root", str(tmp_path)])
    with pytest.raises(ValueError, match="held-out|bolivia"):
        main()
