"""Per-pixel prediction tables: the hand-off from a trained model to the dashboard.

A prediction table has one row per valid pixel of the chips that were scored:

    chip_id, event, row, col      which pixel
    label                         reference label, 0 not water, 1 water
    p_water                       the model's water probability
    pred_water                    1 where p_water is at or above the threshold
    perm_water                    JRC permanent water (hand-labeled chips only)

Any model that yields (chip id, water probability map) pairs can be written
this way, so the dashboard reads every model's predictions the same way. On
disk the table is Parquet partitioned by event, like the pixel table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from floodmap.columns import LABEL_COLUMN, PERMANENT_COLUMN, PREDICTION_COLUMN, PROBABILITY_COLUMN
from floodmap.data import ChipReader, chip_event, valid_mask


def prediction_table(
    predictions: Iterable[tuple[str, np.ndarray]],
    reader: ChipReader,
    threshold: float,
    include_unlabeled: bool = False,
) -> pd.DataFrame:
    """Build the prediction table for (chip id, water probability map) pairs.

    By default, pixels without a label or without radar are left out, as in
    scoring. Set include_unlabeled to retain every radar-valid pixel for
    visualization; unlabeled reference values remain -1.
    """
    parts = []
    for chip_id, probability in predictions:
        s1 = reader.s1(chip_id)
        label = reader.label(chip_id)
        if probability.shape != label.shape or s1.shape[1:] != label.shape:
            raise ValueError(f"inconsistent prediction or radar shape for {chip_id}")
        valid = np.isfinite(s1).all(axis=0)
        if not include_unlabeled:
            valid &= valid_mask(label, s1)
        rows, cols = np.nonzero(valid)
        p_water = probability[rows, cols].astype(np.float64)
        part = pd.DataFrame(
            {
                "chip_id": chip_id,
                "event": chip_event(chip_id),
                "row": rows.astype(np.int16),
                "col": cols.astype(np.int16),
                LABEL_COLUMN: label[rows, cols].astype(np.int8),
                PROBABILITY_COLUMN: p_water,
                PREDICTION_COLUMN: (p_water >= threshold).astype(np.int8),
            }
        )
        if not reader.weak:
            part[PERMANENT_COLUMN] = reader.permanent_water(chip_id)[rows, cols]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def write_prediction_table(table: pd.DataFrame, out: Path) -> None:
    """Write a prediction table as Parquet, one folder per event.

    Refuses to write into an existing folder, so one model's predictions are
    never mixed with another's.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new folder for these predictions")
    for event, rows in table.groupby("event", sort=True):
        partition = out / f"event={event}"
        partition.mkdir(parents=True)
        rows.drop(columns="event").to_parquet(partition / "part-0.parquet", index=False)
