import json

import pandas as pd
import pytest

from floodmap.data import SPLIT_DIR, SPLIT_FILES
from scripts.check_run_artifacts import check_run


@pytest.fixture
def run(tmp_path):
    manifests = tmp_path / SPLIT_DIR
    manifests.mkdir(parents=True)
    for split, ids in {
        "train": ["Ghana_0"], "valid": ["Ghana_1", "Ghana_2"],
        "test": ["Ghana_3"], "bolivia": ["Bolivia_1"],
    }.items():
        (manifests / SPLIT_FILES[split]).write_text("".join(f"{chip}_S1Hand.tif\n" for chip in ids))

    counts = {"tp": 1, "fp": 1, "fn": 0, "tn": 2, "iou": 0.5, "precision": 0.5, "recall": 1.0}
    metrics = {"valid": {
        "best_threshold": 0.3, "at_best_threshold": counts, "per_event_at_best_threshold": {"Ghana": counts},
        "flood_area_mae_at_best_threshold": 0.25,
    }, "test": {**counts, "threshold": 0.3, "per_event": {"Ghana": counts}}, "bolivia": {
        "at_threshold": counts, "threshold": 0.3, "per_event": {"Bolivia": counts}, "flood_area_mae": 0.25,
    }}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    for split, chip in (("valid", "Ghana_1"), ("test", "Ghana_3"), ("bolivia", "Bolivia_1")):
        row = {"chip_id": chip, "event": chip.split("_")[0], "valid_px": 4, "true_water_px": 1,
               "pred_water_px": 2, "true_flood_px": 0, "pred_flood_px": 1}
        rows = [row]
        if split == "valid":
            rows.append({**dict.fromkeys(row, 0), "chip_id": "Ghana_2", "event": "Ghana"})
        pd.DataFrame(rows).to_csv(tmp_path / f"chips_{split}.csv", index=False)
    return tmp_path


def test_check_saved_formats_and_skip_zero_valid_chips(run):
    result = check_run(run, run, final=True)
    for split in ("valid", "test", "bolivia"):
        assert result[split]["flood_area_mae"] == 0.25
        assert result[split]["valid_pixels"] == 4
        assert not result[split]["missing_chips"]
    assert result["valid"]["chips_with_valid_pixels"] == 1


def test_validation_checks_do_not_require_heldout_files(run):
    (run / "chips_test.csv").unlink()
    (run / SPLIT_DIR / SPLIT_FILES["test"]).unlink()
    assert set(check_run(run, run)) == {"threshold", "valid"}


@pytest.mark.parametrize(("column", "value", "message"), [
    ("chip_id", "Bolivia_1", "unexpected chip IDs"),
    ("chip_id", "Ghana_2", "duplicate chip IDs"),
    ("valid_px", 5, "pixel totals disagree"),
    ("pred_flood_px", 2, "MAE differs"),
])
def test_rejects_mismatched_chip_table(run, column, value, message):
    path = run / "chips_valid.csv"
    table = pd.read_csv(path)
    table.loc[0, column] = value
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        check_run(run, run)


def test_rejects_changed_heldout_threshold(run):
    path = run / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["test"]["threshold"] = 0.5
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="threshold differs"):
        check_run(run, run, final=True)
