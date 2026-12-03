import numpy as np
import pandas as pd
import pytest

from floodmap.columns import CLOUD_COLUMN, KEY_COLUMNS, LABEL_COLUMN, PERMANENT_COLUMN, feature_names
from floodmap.models.xgboost_model import make_classifier
from floodmap.tabular import class_fractions, load_pixel_table, predict_chips, sample_pixel_table


def test_pixel_table_round_trips_through_parquet(tmp_path):
    names = list(feature_names())
    rng = np.random.default_rng(2)
    table = pd.DataFrame(rng.normal(size=(50, len(names))).astype(np.float32), columns=names)
    table.insert(0, "col", np.arange(50, dtype=np.int16))
    table.insert(0, "row", np.zeros(50, dtype=np.int16))
    table.insert(0, "event", "Ghana")
    table.insert(0, "chip_id", "Ghana_1")
    table[LABEL_COLUMN] = np.r_[np.full(5, -1), rng.integers(0, 2, 45)].astype(np.int8)
    table["extra_column"] = 0.0  # the Spark table may carry more columns than a model needs
    table.to_parquet(tmp_path / "pixels.parquet")

    loaded = load_pixel_table(tmp_path / "pixels.parquet")
    assert len(loaded) == 45 and "extra_column" not in loaded.columns
    assert list(loaded.columns[4:-1]) == names


CHIPS = ["Ghana_1", "India_2"]
EVERY_PIXEL = {0: 1.0, 1: 1.0}


def test_sampled_table_follows_the_column_contract(reader, stats):
    table = sample_pixel_table(CHIPS, reader, stats, EVERY_PIXEL)
    assert list(table.columns) == [*KEY_COLUMNS, *feature_names(), LABEL_COLUMN, PERMANENT_COLUMN]
    assert len(table) == 2 * reader.valid_per_chip  # every valid pixel, and only those
    assert set(table[LABEL_COLUMN]) == {0, 1}
    assert table.groupby("chip_id", observed=True)["event"].first().to_dict() == {"Ghana_1": "Ghana", "India_2": "India"}
    assert not ((table["row"] == 0) & (table["col"] == 0)).any()  # the pixel without radar

    with_optical = sample_pixel_table(CHIPS, reader, stats, EVERY_PIXEL, optical=True)
    assert {"ndwi", "mndwi", CLOUD_COLUMN} <= set(with_optical.columns)
    assert len(with_optical) == len(table)
    cloud = with_optical[CLOUD_COLUMN]
    assert cloud.any() and (~cloud).any()
    assert with_optical.loc[cloud, ["ndwi", "mndwi"]].isna().all().all()
    assert with_optical.loc[~cloud, ["ndwi", "mndwi"]].notna().all().all()


def test_class_fractions_give_the_requested_water_share(reader, stats):
    everything = sample_pixel_table(CHIPS, reader, stats, EVERY_PIXEL)
    n_water = int(everything[LABEL_COLUMN].sum())
    fractions = class_fractions(CHIPS, reader, rows=100, water_share=0.5)
    assert fractions[1] == min(1.0, 50 / n_water)
    assert fractions[0] == min(1.0, 50 / (len(everything) - n_water))


def test_optical_training_table_requires_the_cloud_mask_contract(tmp_path, reader, stats):
    table = sample_pixel_table(CHIPS, reader, stats, EVERY_PIXEL, optical=True)
    masked = tmp_path / "masked.parquet"
    legacy = tmp_path / "legacy.parquet"
    table.to_parquet(masked, index=False)
    table.drop(columns=CLOUD_COLUMN).to_parquet(legacy, index=False)

    loaded = load_pixel_table(masked, optical=True)
    assert len(loaded) == len(table)
    assert list(loaded.columns) == [*KEY_COLUMNS, *feature_names(optical=True), LABEL_COLUMN]
    assert loaded.loc[table[CLOUD_COLUMN], ["ndwi", "mndwi"]].isna().all().all()
    with pytest.raises(ValueError, match="Optical training requires an A6 pixel table"):
        load_pixel_table(legacy, optical=True)


def test_chips_are_scored_as_probability_maps(reader, stats):
    table = sample_pixel_table(CHIPS, reader, stats, EVERY_PIXEL)
    model = make_classifier(rounds=20).fit(table[list(feature_names())], table[LABEL_COLUMN])

    maps = dict(predict_chips(model.get_booster(), CHIPS, reader, stats))
    assert set(maps) == set(CHIPS)
    probability = maps["Ghana_1"]
    assert probability.shape == (reader.size, reader.size)
    assert probability.min() >= 0 and probability.max() <= 1
    # The label is a threshold on VH, so the model should recover it almost exactly.
    label = reader.label("Ghana_1")
    assert ((probability >= 0.5) == (label == 1))[label != -1].mean() > 0.95
