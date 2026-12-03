"""Column names of the pixel table.

The pixel table has one row per valid pixel. It is the hand-off between the
preprocessing job, which writes it, and the tabular models, which read it, so
the names are defined once, here, with nothing to import.

    chip_id, event, row, col      which pixel
    vv, vh, vv_minus_vh           Sentinel-1 backscatter in dB
    {vv,vh}_{mean,std}{3,7}       window statistics within the chip
    ndwi, mndwi                   Sentinel-2 water indices (optional)
    cloud                         Sentinel-2 cloud flag (optical tables only)
    label                         0 not water, 1 water, -1 no data
    perm_water                    JRC permanent water (hand-labeled chips only)

floodmap/features.py computes the feature columns from a chip.

A prediction table (floodmap/predictions.py) keeps the key, label and
perm_water columns and replaces the features with two more:

    p_water                       a model's water probability
    pred_water                    1 where p_water is at or above the threshold
"""

from __future__ import annotations

KEY_COLUMNS = ("chip_id", "event", "row", "col")
LABEL_COLUMN = "label"
PERMANENT_COLUMN = "perm_water"
PROBABILITY_COLUMN = "p_water"
PREDICTION_COLUMN = "pred_water"

TEXTURE_WINDOWS = (3, 7)
RADAR_FEATURES = ("vv", "vh", "vv_minus_vh")
TEXTURE_FEATURES = tuple(
    f"{band}_{stat}{window}" for window in TEXTURE_WINDOWS for band in ("vv", "vh") for stat in ("mean", "std")
)
OPTICAL_FEATURES = ("ndwi", "mndwi")
CLOUD_COLUMN = "cloud"


def feature_names(optical: bool = False) -> tuple[str, ...]:
    """Feature columns in model order. `optical` adds the Sentinel-2 water indices."""
    return RADAR_FEATURES + TEXTURE_FEATURES + (OPTICAL_FEATURES if optical else ())
