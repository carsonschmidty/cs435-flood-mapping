import pytest

from scripts.spark_ingest import assign_splits, exclude_held_out_event, parse_weak_chip_id


def test_assign_splits_keeps_csv_splits_and_moves_all_bolivia_chips_to_holdout():
    splits = assign_splits(
        {
            "train": ["Ghana_1", "Bolivia_2"],
            "valid": ["India_3"],
            "test": ["USA_4"],
            "bolivia": ["Bolivia_5"],
        },
        held_out_event="Bolivia",
    )

    assert splits == {
        "train": ["Ghana_1"],
        "valid": ["India_3"],
        "test": ["USA_4"],
        "bolivia": ["Bolivia_2", "Bolivia_5"],
    }


def test_assign_splits_rejects_non_bolivia_chips_in_bolivia_csv():
    with pytest.raises(ValueError, match="not in Bolivia"):
        assign_splits(
            {"train": [], "valid": [], "test": [], "bolivia": ["Ghana_1"]},
            held_out_event="Bolivia",
        )


def test_assign_splits_rejects_chips_duplicated_across_regular_splits():
    with pytest.raises(ValueError, match="multiple split CSVs"):
        assign_splits(
            {"train": ["Ghana_1"], "valid": ["Ghana_1"], "test": [], "bolivia": []},
            held_out_event="Bolivia",
        )


def test_weak_chip_paths_and_holdout_filter():
    assert parse_weak_chip_id("/data/Ghana_103272_S1Weak.tif") == "Ghana_103272"
    assert parse_weak_chip_id("/data/Ghana_103272_S1Hand.tif") is None
    assert exclude_held_out_event(
        ["Bolivia_1", "Ghana_2", "Ghana_2", "India_3"], held_out_event="Bolivia"
    ) == ["Ghana_2", "India_3"]
