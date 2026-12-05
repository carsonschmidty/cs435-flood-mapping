import numpy as np
import pandas as pd
import pytest

from floodmap.dashboard_triage import HIGH_COLOR, LOW_COLOR, chip_row, fit_zoom, latest_pick, share_color
from floodmap.metrics import ChipScores
from floodmap.triage import triage_table


def chip_maps():
    """A 2x4 chip: one unlabeled pixel, one without radar, one permanent-water pixel."""
    label = np.array([[1, 1, 0, 0], [1, -1, 0, 1]], dtype=np.int16)
    radar_valid = np.array([[True, True, True, True], [True, True, True, False]])
    permanent = np.array([[True, False, False, False], [False, False, False, False]])
    probability = np.array([[0.9, 0.8, 0.7, 0.1], [0.2, 0.9, 0.4, 0.9]], dtype=np.float32)
    predicted = (probability >= 0.5).astype(np.int8)
    return probability, predicted, radar_valid, label, permanent


def test_chip_row_matches_the_scoring_table():
    probability, predicted, radar_valid, label, permanent = chip_maps()
    row = chip_row("Bolivia_1", probability, predicted, radar_valid, label, permanent)

    valid = radar_valid & (label != -1)
    scores = ChipScores()
    scores.add("Bolivia_1", probability[valid], label[valid], permanent[valid])
    expected = scores.chip_table(0.5).iloc[0].to_dict()
    assert row.keys() == expected.keys()
    for key, value in expected.items():
        assert row[key] == pytest.approx(value), key
    # Six valid pixels; the hit under permanent water is water but not flood.
    assert (row["valid_px"], row["pred_water_px"], row["pred_flood_px"], row["true_flood_px"]) == (6, 3, 2, 2)


def test_chip_rows_feed_the_triage_table():
    probability, predicted, radar_valid, label, permanent = chip_maps()
    dry = np.zeros_like(predicted)
    rows = [
        chip_row("Bolivia_2", np.full(probability.shape, 0.5, dtype=np.float32), dry, radar_valid, label, permanent),
        chip_row("Bolivia_1", probability, predicted, radar_valid, label, permanent),
    ]
    table, _ = triage_table(pd.DataFrame(rows))
    assert table["chip_id"].tolist() == ["Bolivia_1", "Bolivia_2"]
    assert table["review"].tolist() == [False, True]  # the coin-flip chip is the least certain


def test_share_color_runs_from_low_to_high():
    assert share_color(0.0, 0.6) == LOW_COLOR
    assert share_color(0.6, 0.6) == share_color(0.9, 0.6) == HIGH_COLOR
    assert share_color(0.2, 0.0) == LOW_COLOR
    middle = share_color(0.3, 0.6)
    assert all(min(low, high) < value < max(low, high) for value, low, high in zip(middle, LOW_COLOR, HIGH_COLOR))


def test_fit_zoom_keeps_the_whole_box_in_the_panel():
    zoom = fit_zoom(lon_span=0.74, lat_span=3.22, width_px=380, height_px=480)
    degrees_per_pixel = 360 / (512 * 2**zoom)
    assert 3.22 / degrees_per_pixel < 480 and 0.74 / degrees_per_pixel < 380
    assert 3.22 / degrees_per_pixel > 480 / 2  # and not zoomed out further than needed
    assert fit_zoom(0.0, 0.0, 380, 480) == 10.0


def test_latest_pick_follows_the_control_that_changed():
    state = {}
    assert latest_pick(state, {"map": None, "table": None}, "A") == "A"
    assert latest_pick(state, {"map": "B", "table": None}, "A") == "B"
    assert latest_pick(state, {"map": "B", "table": "C"}, "A") == "C"
    state["chip"] = "D"  # chosen in the drop-down; the unchanged map and table selections do not override it
    assert latest_pick(state, {"map": "B", "table": "C"}, "A") == "D"
    assert latest_pick(state, {"map": "A", "table": "C"}, "A") == "A"
