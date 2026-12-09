"""Load and render the staged Bolivia rasters and per-pixel predictions."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

PREDICTION_COLUMNS = ("row", "col", "p_water", "pred_water")


def read_chip_index(data_dir: Path) -> list[dict[str, str]]:
    path = data_dir / "chips.csv"
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"chip_id", "date", "lon", "lat"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")
        chips = [row for row in reader if row.get("split") == "bolivia"]
    if not chips:
        raise ValueError(f"{path} contains no Bolivia chips")
    return chips


def _read_raster(path: Path) -> tuple[np.ndarray, rasterio.Affine, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dashboard raster is missing: {path}")
    with rasterio.open(path) as src:
        return src.read(), src.transform, src.crs


def load_s2_true_color(data_dir: Path, chip_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Render B04/B03/B02 on the radar grid and return the optical validity mask."""
    path = data_dir / "S2Hand" / f"{chip_id}_S2Hand.tif"
    with rasterio.open(path) as optical, rasterio.open(data_dir / "S1Hand" / f"{chip_id}_S1Hand.tif") as radar:
        if (optical.crs, optical.transform, optical.shape) != (radar.crs, radar.transform, radar.shape):
            raise ValueError(f"{path} is not aligned with the S1 raster")
        if optical.count != 13:
            raise ValueError(f"{path} has {optical.count} bands; expected 13")
        bands = optical.read((4, 3, 2), masked=True)

    valid = (~np.ma.getmaskarray(bands) & np.isfinite(bands.data)).all(axis=0)
    rgb = np.zeros((*valid.shape, 3), dtype=np.uint8)
    if valid.any():
        pixels = bands.data[:, valid].T
        # Share the stretch across channels to keep their relative brightness.
        low, high = np.percentile(pixels, [2, 98])
        scaled = np.clip((pixels - low) / max(high - low, 1), 0, 1)
        rgb[valid] = np.round(scaled ** 0.65 * 255).astype(np.uint8)
    return rgb, valid


def load_chip_rasters(data_dir: Path, chip_id: str) -> dict[str, np.ndarray]:
    """Read the S1 image and reference masks, checking their pixel alignment."""
    layer_files = {
        "s1": ("S1Hand", "S1Hand", 2),
        "hand": ("LabelHand", "LabelHand", 1),
        "jrc": ("JRCWaterHand", "JRCWaterHand", 1),
        "otsu": ("S1OtsuLabelHand", "S1OtsuLabelHand", 1),
    }
    arrays: dict[str, np.ndarray] = {}
    reference_shape = None
    reference_transform = None
    reference_crs = None
    for key, (folder, suffix, bands) in layer_files.items():
        path = data_dir / folder / f"{chip_id}_{suffix}.tif"
        data, transform, crs = _read_raster(path)
        if data.shape[0] != bands:
            raise ValueError(f"{path} has {data.shape[0]} bands; expected {bands}")
        shape = data.shape[1:]
        if reference_shape is None:
            reference_shape, reference_transform, reference_crs = shape, transform, crs
        elif (
            shape != reference_shape
            or crs != reference_crs
            or not np.allclose(tuple(transform)[:6], tuple(reference_transform)[:6], rtol=0, atol=1e-12)
        ):
            raise ValueError(f"{path} is not aligned with the S1 raster for {chip_id}")
        arrays[key] = data if key == "s1" else data[0]
    arrays["radar_valid"] = np.isfinite(arrays["s1"]).all(axis=0)
    return arrays


def load_prediction_map(
    prediction_dir: Path,
    chip_id: str,
    shape: tuple[int, int],
    radar_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one chip from a Parquet prediction directory and validate coverage."""
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory does not exist: {prediction_dir}")
    table = pd.read_parquet(
        prediction_dir,
        columns=list(PREDICTION_COLUMNS),
        filters=[("chip_id", "=", chip_id)],
    )
    if table.empty:
        raise ValueError(f"No prediction rows for {chip_id} in {prediction_dir}")

    rows = table["row"].to_numpy(dtype=np.int64)
    cols = table["col"].to_numpy(dtype=np.int64)
    height, width = shape
    if ((rows < 0) | (rows >= height) | (cols < 0) | (cols >= width)).any():
        raise ValueError(f"Prediction coordinates are outside the raster for {chip_id}")
    flat = rows * width + cols
    if np.unique(flat).size != flat.size:
        raise ValueError(f"Duplicate prediction coordinates for {chip_id}")

    probability = np.full(shape, np.nan, dtype=np.float32)
    predicted = np.full(shape, -1, dtype=np.int8)
    row_probabilities = table["p_water"].to_numpy(dtype=np.float32)
    row_predictions = table["pred_water"].to_numpy(dtype=np.int8)
    if not np.isfinite(row_probabilities).all() or ((row_probabilities < 0) | (row_probabilities > 1)).any():
        raise ValueError(f"Invalid water probabilities for {chip_id}")
    if not np.isin(row_predictions, [0, 1]).all():
        raise ValueError(f"Invalid binary predictions for {chip_id}")
    probability[rows, cols] = row_probabilities
    predicted[rows, cols] = row_predictions
    if not np.array_equal(np.isfinite(probability), radar_valid):
        raise ValueError(
            f"Predictions for {chip_id} must cover every and only radar-valid pixel; "
            f"expected {int(radar_valid.sum())} rows, found {len(table)}"
        )
    return probability, predicted


def _scale_band(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    usable = valid & np.isfinite(band)
    scaled = np.zeros(band.shape, dtype=np.float32)
    if not usable.any():
        return scaled
    low, high = np.percentile(band[usable], [2, 98])
    if high <= low:
        high = low + 1
    scaled[usable] = np.clip((band[usable] - low) / (high - low), 0, 1)
    return scaled


def render_s1(s1: np.ndarray, radar_valid: np.ndarray, band: str) -> np.ndarray:
    """Create an 8-bit RGB display for VV, VH, or a false-color S1 composite."""
    if band == "VV":
        gray = _scale_band(s1[0], radar_valid)
        rgb = np.repeat(gray[..., None], 3, axis=2)
    elif band == "VH":
        gray = _scale_band(s1[1], radar_valid)
        rgb = np.repeat(gray[..., None], 3, axis=2)
    elif band == "S1 composite":
        vv = _scale_band(s1[0], radar_valid)
        vh = _scale_band(s1[1], radar_valid)
        difference = _scale_band(s1[0] - s1[1], radar_valid)
        rgb = np.stack((vv, vh, difference), axis=2)
    else:
        raise ValueError(f"Unknown S1 display band: {band}")
    rgb[~radar_valid] = 0
    return np.round(rgb * 255).astype(np.uint8)


def blend_overlay(
    image: np.ndarray,
    strength: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    opacity: float,
) -> np.ndarray:
    """Blend a single-color categorical or probability overlay onto RGB."""
    if image.ndim != 3 or image.shape[2] != 3 or strength.shape != image.shape[:2] or mask.shape != strength.shape:
        raise ValueError("Image, overlay strength, and mask dimensions do not match")
    if not 0 <= opacity <= 1:
        raise ValueError("Overlay opacity must be between 0 and 1")
    alpha = np.where(mask, np.clip(strength, 0, 1) * opacity, 0).astype(np.float32)[..., None]
    color_array = np.asarray(color, dtype=np.float32)
    return np.round(image * (1 - alpha) + color_array * alpha).astype(np.uint8)
