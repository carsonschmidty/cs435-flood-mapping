import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from floodmap.features import VISIBLE_CLOUD_CUTOFF
from scripts.spark_ingest import _read_chip_batches, assign_splits, exclude_held_out_event, parse_weak_chip_id
from tests.test_data import write_tif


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


def test_optical_ingest_keeps_cloud_rows_and_writes_missing_indices(tmp_path, stats):
    s2 = np.full((13, 1, 2), 500, dtype=np.int16)
    s2[1:4, 0, 0] = VISIBLE_CLOUD_CUTOFF
    rasters = {
        "s1": np.full((2, 1, 2), -15, dtype=np.float32),
        "label": np.array([[[1, 0]]], dtype=np.int16),
        "jrc": np.zeros((1, 1, 2), dtype=np.int16),
        "s2": s2,
    }
    records = []
    for kind, raster in rasters.items():
        path = tmp_path / f"{kind}.tif"
        write_tif(path, raster)
        records.append({"chip_id": "Ghana_1", "event": "Ghana", "kind": kind, "content": path.read_bytes()})

    (rows,) = _read_chip_batches(iter([pd.DataFrame(records)]), stats, optical=True, weak=False)
    arrow = pa.Table.from_pandas(rows)
    assert arrow["label"].to_pylist() == [1, 0]
    assert arrow["cloud"].to_pylist() == [True, False]
    assert arrow["ndwi"].to_pylist() == [None, 0.0]
    assert arrow["mndwi"].to_pylist() == [None, 0.0]


def test_bolivia_full_ingest_keeps_unlabeled_radar_pixels_only(tmp_path, stats):
    s1 = np.full((2, 1, 3), -15, dtype=np.float32)
    s1[0, 0, 2] = np.nan
    rasters = {
        "s1": s1,
        "label": np.array([[[1, -1, 0]]], dtype=np.int16),
        "jrc": np.zeros((1, 1, 3), dtype=np.int16),
    }
    records = []
    for kind, raster in rasters.items():
        path = tmp_path / f"{kind}.tif"
        write_tif(path, raster)
        records.append({"chip_id": "Bolivia_1", "event": "Bolivia", "kind": kind, "content": path.read_bytes()})

    (rows,) = _read_chip_batches(
        iter([pd.DataFrame(records)]), stats, optical=False, weak=False, include_unlabeled=True
    )
    assert rows["label"].tolist() == [1, -1]
