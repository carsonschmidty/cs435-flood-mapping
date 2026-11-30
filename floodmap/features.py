"""Per-pixel features for the tabular models.

These are the feature columns of the pixel table, in the order given by
floodmap.columns.feature_names. This module is the reference definition of each
one: a Parquet pixel table whose columns match it can be fed straight to the
tabular trainers.

    radar    vv, vh, vv_minus_vh                       (dB, clipped)
    texture  {vv,vh}_{mean,std}{3,7}                   (windowed, within the chip)
    optical  ndwi, mndwi                               (hand-labeled chips only)

Texture windows never look outside the chip, so they can be computed inside one
chip's task with no shuffle. At a chip edge, or next to missing radar pixels,
the window statistics use only the pixels that exist.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from floodmap.columns import TEXTURE_WINDOWS
from floodmap.data import S2_BANDS
from floodmap.normalize import NormStats

_GREEN, _NIR, _SWIR = (S2_BANDS.index(band) for band in ("B3", "B8", "B11"))


def windowed_mean_std(band: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of a size x size window over the finite pixels in it.

    Pixels outside the chip and NaN pixels are left out of the window rather
    than padded, so the result is NaN only where the whole window is missing.
    """
    finite = np.isfinite(band)
    filled = np.where(finite, band, 0.0).astype(np.float64)
    count = uniform_filter(finite.astype(np.float64), size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = uniform_filter(filled, size, mode="constant") / count
        mean_sq = uniform_filter(filled * filled, size, mode="constant") / count
        std = np.sqrt(np.clip(mean_sq - mean * mean, 0.0, None))
    empty = count < 0.5 / (size * size)
    mean[empty] = np.nan
    std[empty] = np.nan
    return mean.astype(np.float32), std.astype(np.float32)


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), NaN where the denominator is zero."""
    total = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total != 0, (a - b) / total, np.nan).astype(np.float32)


def pixel_features(s1: np.ndarray, stats: NormStats, s2: np.ndarray | None = None) -> np.ndarray:
    """Feature stack of shape (F, H, W), ordered as feature_names(optical=s2 is not None).

    Radar bands are clipped to the training-split range first, so the texture
    statistics are not dominated by a few extreme returns. Values are left in
    dB: tree models do not need standardized inputs.
    """
    vv, vh = stats.s1.clip(s1)
    layers = [vv, vh, vv - vh]
    for window in TEXTURE_WINDOWS:
        for band in (vv, vh):
            layers.extend(windowed_mean_std(band, window))
    if s2 is not None:
        layers.append(normalized_difference(s2[_GREEN], s2[_NIR]))  # NDWI (McFeeters)
        layers.append(normalized_difference(s2[_GREEN], s2[_SWIR]))  # MNDWI (Xu)
    return np.stack(layers).astype(np.float32)
