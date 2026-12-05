"""Triage list and chip map for the dashboard, from the rasters and predictions it already loads.

Each chip is reduced to the row that floodmap.metrics writes to chips_<split>.csv,
counted on the same pixels: hand-labeled, with both radar bands present. The rows
then go through floodmap.triage, so the list in the app is the one
scripts/triage.py writes for the same predictions.
"""

from __future__ import annotations

import math
from typing import MutableMapping

import numpy as np

from floodmap.data import NO_DATA, chip_event
from floodmap.metrics import ratio

# Map colors run from light to dark in one hue as the predicted flooded share rises.
LOW_COLOR, HIGH_COLOR = (214, 230, 245), (8, 69, 148)


def chip_row(
    chip_id: str,
    probability: np.ndarray,
    predicted: np.ndarray,
    radar_valid: np.ndarray,
    label: np.ndarray,
    permanent: np.ndarray,
) -> dict:
    """One chip's row of the per-chip table that floodmap.triage ranks.

    probability and predicted are the maps from load_prediction_map. Flood pixels
    are water pixels outside permanent water. mean_entropy is the mean binary
    entropy of the water probabilities in bits.
    """
    valid = radar_valid & (label != NO_DATA)
    water = valid & (label == 1)
    called = valid & (predicted == 1)
    outside_permanent = valid & ~permanent
    n, n_water = int(valid.sum()), int(water.sum())
    tp, fp = int((called & water).sum()), int((called & ~water).sum())
    true_flood, pred_flood = int((water & outside_permanent).sum()), int((called & outside_permanent).sum())
    p = np.clip(probability[valid].astype(np.float64), 1e-7, 1 - 1e-7)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return {
        "chip_id": chip_id,
        "event": chip_event(chip_id),
        "valid_px": n,
        "true_water_px": n_water,
        "pred_water_px": tp + fp,
        "true_flood_px": true_flood,
        "pred_flood_px": pred_flood,
        "true_flood_frac": ratio(true_flood, n),
        "pred_flood_frac": ratio(pred_flood, n),
        "iou": ratio(tp, n_water + fp),
        "mean_entropy": ratio(float(entropy.sum()), n),
    }


def share_color(share: float, highest: float) -> tuple[int, int, int]:
    """Color of a chip on the map: LOW_COLOR at a share of 0, HIGH_COLOR at the highest share shown."""
    position = min(max(share / highest, 0.0), 1.0) if highest > 0 else 0.0
    return tuple(round(low + (high - low) * position) for low, high in zip(LOW_COLOR, HIGH_COLOR))


def fit_zoom(lon_span: float, lat_span: float, width_px: int, height_px: int, margin: float = 1.3) -> float:
    """Web-map zoom level at which a box of the given size in degrees fits the panel with a margin.

    At zoom z the world is 512 * 2**z pixels wide. The answer is capped so that
    a single point or a tight cluster does not zoom in past the chip scale.
    """
    degrees_per_pixel = max(lon_span / width_px, lat_span / height_px) * margin
    if degrees_per_pixel <= 0:
        return 10.0
    return min(math.log2(360 / (512 * degrees_per_pixel)), 10.0)


def latest_pick(state: MutableMapping, picks: dict[str, str | None], default: str) -> str:
    """The chip to show when several controls can choose one.

    picks maps a control's name to the chip it currently selects, or None. A
    control takes over only when its selection changes, so the control used
    last wins and the choice is kept in state["chip"] between reruns.
    """
    for source, chip_id in picks.items():
        if chip_id is not None and state.get(f"last_{source}") != chip_id:
            state["chip"] = chip_id
        state[f"last_{source}"] = chip_id
    if "chip" not in state:
        state["chip"] = default
    return state["chip"]
