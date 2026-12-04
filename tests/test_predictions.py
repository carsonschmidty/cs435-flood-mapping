import numpy as np
import pandas as pd
import pytest

from floodmap.data import valid_mask
from floodmap.metrics import score_chips
from floodmap.predictions import prediction_table, write_prediction_table

CHIPS = ["Ghana_1", "India_2"]
COLUMNS = ["chip_id", "event", "row", "col", "label", "p_water", "pred_water", "perm_water"]


def probability_maps(reader) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    return [(chip_id, rng.random((reader.size, reader.size), dtype=np.float32)) for chip_id in CHIPS]


def test_one_row_per_valid_pixel_with_the_agreed_columns(reader):
    predictions = probability_maps(reader)
    table = prediction_table(predictions, reader, threshold=0.6)

    assert list(table.columns) == COLUMNS
    assert len(table) == len(CHIPS) * reader.valid_per_chip
    assert table["row"].dtype == table["col"].dtype == np.int16
    assert table["label"].dtype == table["pred_water"].dtype == np.int8
    assert table["p_water"].dtype == np.float64 and table["perm_water"].dtype == bool
    assert set(table["event"]) == {"Ghana", "India"}

    for chip_id, probability in predictions:
        rows = table[table["chip_id"] == chip_id]
        valid = valid_mask(reader.label(chip_id), reader.s1(chip_id))
        at = (rows["row"].to_numpy(), rows["col"].to_numpy())
        assert valid[at].all() and len(rows) == valid.sum()
        np.testing.assert_array_equal(rows["label"], reader.label(chip_id)[at])
        np.testing.assert_array_equal(rows["p_water"], probability[at].astype(np.float64))
        np.testing.assert_array_equal(rows["perm_water"], reader.permanent_water(chip_id)[at])


def test_include_unlabeled_keeps_every_radar_valid_pixel(reader):
    table = prediction_table(probability_maps(reader), reader, threshold=0.5, include_unlabeled=True)

    assert len(table) == len(CHIPS) * (reader.size * reader.size - 1)
    assert (table["label"] == -1).any()
    for chip_id in CHIPS:
        rows = table[table["chip_id"] == chip_id]
        at = (rows["row"].to_numpy(), rows["col"].to_numpy())
        assert np.isfinite(reader.s1(chip_id)[:, at[0], at[1]]).all()


def test_thresholded_column_agrees_with_scoring(reader):
    predictions = probability_maps(reader)
    scores = score_chips(predictions, reader)
    for threshold in (0.25, 0.5, 0.85):
        table = prediction_table(predictions, reader, threshold)
        confusion = scores.pooled(threshold)
        water = table["label"] == 1
        assert int((table["pred_water"][water] == 1).sum()) == confusion.tp
        assert int((table["pred_water"][~water] == 1).sum()) == confusion.fp


def test_weakly_labeled_chips_have_no_permanent_water_column(reader):
    reader.weak = True
    table = prediction_table(probability_maps(reader), reader, threshold=0.5)
    assert list(table.columns) == COLUMNS[:-1]


def test_written_table_reads_back_partitioned_by_event(tmp_path, reader):
    table = prediction_table(probability_maps(reader), reader, threshold=0.5)
    out = tmp_path / "predictions"
    write_prediction_table(table, out)

    assert sorted(p.name for p in out.iterdir()) == ["event=Ghana", "event=India"]
    saved = pd.read_parquet(out)
    assert set(saved.columns) == set(COLUMNS) and len(saved) == len(table)
    ghana = saved[saved["event"] == "Ghana"].sort_values(["row", "col"])
    expected = table[table["event"] == "Ghana"].sort_values(["row", "col"])
    np.testing.assert_array_equal(ghana["p_water"], expected["p_water"])

    with pytest.raises(FileExistsError):
        write_prediction_table(table, out)
