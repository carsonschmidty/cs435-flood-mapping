"""Pixel tables for the tabular models, and XGBoost scoring of whole chips.

A pixel table has one row per valid pixel:

    chip_id, event, row, col, <feature columns>, label, perm_water

perm_water is the JRC permanent-water flag; it is present for hand-labeled
chips only. Optical tables also carry the cloud flag as metadata.
This is the same shape the Spark preprocessing job writes to
Parquet, so the XGBoost trainers accept either a table built here from the
GeoTIFFs or a Parquet pixel table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import xgboost as xgb

from floodmap.columns import CLOUD_COLUMN, KEY_COLUMNS, LABEL_COLUMN, PERMANENT_COLUMN, feature_names
from floodmap.data import ChipReader, chip_event, valid_mask
from floodmap.features import cloud_mask, pixel_features
from floodmap.normalize import NormStats


def class_fractions(chip_ids: list[str], reader: ChipReader, rows: int, water_share: float) -> dict[int, float]:
    """Per-class sampling fractions that give about `rows` rows with the given water share.

    The result is what Spark's DataFrame.sampleBy("label", fractions) takes, so
    the same numbers reproduce this sample on the full pixel table.
    """
    n_water = n_other = 0
    for chip_id in chip_ids:
        label = reader.label(chip_id)
        valid = valid_mask(label, reader.s1(chip_id))
        n_water += int((label[valid] == 1).sum())
        n_other += int((label[valid] == 0).sum())
    return {
        0: min(1.0, rows * (1 - water_share) / max(n_other, 1)),
        1: min(1.0, rows * water_share / max(n_water, 1)),
    }


def sample_pixel_table(
    chip_ids: list[str],
    reader: ChipReader,
    stats: NormStats,
    fractions: dict[int, float],
    optical: bool = False,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a pixel table, keeping each valid pixel with its class's fraction."""
    names = feature_names(optical)
    rng = np.random.default_rng(seed)
    parts = []
    for chip_id in chip_ids:
        s1 = reader.s1(chip_id)
        label = reader.label(chip_id)
        keep_prob = np.where(label == 1, fractions[1], fractions[0])
        keep = valid_mask(label, s1) & (rng.random(label.shape) < keep_prob)
        if not keep.any():
            continue
        s2 = reader.s2(chip_id) if optical else None
        cloud = cloud_mask(s2) if s2 is not None else None
        features = pixel_features(s1, stats, s2, cloud=cloud)
        rows, cols = np.nonzero(keep)
        part = pd.DataFrame(features[:, rows, cols].T, columns=list(names))
        part.insert(0, "col", cols.astype(np.int16))
        part.insert(0, "row", rows.astype(np.int16))
        part.insert(0, "event", chip_event(chip_id))
        part.insert(0, "chip_id", chip_id)
        part[LABEL_COLUMN] = label[rows, cols]
        if cloud is not None:
            part[CLOUD_COLUMN] = cloud[rows, cols]
        if not reader.weak:
            part[PERMANENT_COLUMN] = reader.permanent_water(chip_id)[rows, cols]
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table["chip_id"] = table["chip_id"].astype("category")
    table["event"] = table["event"].astype("category")
    return table


def load_pixel_table(path: Path, optical: bool = False) -> pd.DataFrame:
    """Read a Parquet pixel table (file or partitioned directory), dropping no-data rows."""
    columns = [*KEY_COLUMNS, *feature_names(optical), LABEL_COLUMN]
    if optical and CLOUD_COLUMN not in ds.dataset(path, format="parquet", partitioning="hive").schema.names:
        raise ValueError("Optical training requires an A6 pixel table with a cloud column. Re-export the training data.")
    table = pd.read_parquet(path, columns=columns)
    return table[table[LABEL_COLUMN] != -1].reset_index(drop=True)


def predict_chips(
    booster: xgb.Booster, chip_ids: list[str], reader: ChipReader, stats: NormStats, optical: bool = False
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (chip id, water probability map) for whole chips.

    Pixels with missing radar get a prediction too; scoring ignores them.
    """
    names = list(feature_names(optical))
    for chip_id in chip_ids:
        s1 = reader.s1(chip_id)
        features = pixel_features(s1, stats, reader.s2(chip_id) if optical else None)
        height, width = features.shape[1:]
        matrix = xgb.DMatrix(features.reshape(len(names), -1).T, feature_names=names)
        yield chip_id, booster.predict(matrix).reshape(height, width)
