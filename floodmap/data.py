"""Chip index, splits and raster reading for Sen1Floods11 v1.1.

The data root mirrors the public bucket layout (see scripts/download_data.py).
Everything that decides which pixels count as valid lives here, so the tabular
and the segmentation models are trained and scored on exactly the same pixels.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

HAND_DIR = "v1.1/data/flood_events/HandLabeled"
WEAK_DIR = "v1.1/data/flood_events/WeaklyLabeled"
SPLIT_DIR = "v1.1/splits/flood_handlabeled"

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}
# Splits that may be scored only once, after the final model is chosen.
HELD_OUT_SPLITS = ("test", "bolivia")
# The unseen-event test. No chip from this event may be used for training,
# including the weakly labeled ones.
HELD_OUT_EVENT = "Bolivia"

NO_DATA = -1
S1_BANDS = ("vv", "vh")
S2_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
WEAK_LABEL_SOURCES = {"otsu": "S1OtsuLabelWeak", "s2index": "S2IndexLabelWeak"}


def data_root() -> Path:
    return Path(os.environ.get("SEN1FLOODS11_ROOT", Path.home() / "data" / "sen1floods11"))


def chip_event(chip_id: str) -> str:
    """Flood event a chip belongs to, e.g. 'Sri-Lanka_101973' -> 'Sri-Lanka'."""
    return chip_id.split("_", 1)[0]


def split_chips(split: str, root: Path | None = None) -> list[str]:
    """Chip ids of one hand-labeled split, in the order of the dataset's own split file."""
    root = root or data_root()
    with open(root / SPLIT_DIR / SPLIT_FILES[split], newline="") as handle:
        return [row[0].replace("_S1Hand.tif", "") for row in csv.reader(handle) if row]


def weak_chips(root: Path | None = None, exclude_events: tuple[str, ...] = (HELD_OUT_EVENT,)) -> list[str]:
    """Weakly labeled chip ids, without the held-out event unless asked otherwise."""
    root = root or data_root()
    names = sorted(p.name for p in (root / WEAK_DIR / "S1Weak").glob("*_S1Weak.tif"))
    ids = [name.replace("_S1Weak.tif", "") for name in names]
    return [chip for chip in ids if chip_event(chip) not in exclude_events]


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


@dataclass(frozen=True)
class ChipReader:
    """Reads the rasters of one chip family (hand-labeled or weakly labeled)."""

    root: Path
    weak: bool = False
    weak_labels: str = "otsu"

    @property
    def _dir(self) -> Path:
        return self.root / (WEAK_DIR if self.weak else HAND_DIR)

    @property
    def _suffix(self) -> str:
        return "Weak" if self.weak else "Hand"

    def s1(self, chip_id: str) -> np.ndarray:
        """Sentinel-1 backscatter in dB, float32 (2, H, W) ordered VV, VH. May contain NaN."""
        name = f"S1{self._suffix}"
        return _read(self._dir / name / f"{chip_id}_{name}.tif").astype(np.float32)

    def s2(self, chip_id: str) -> np.ndarray:
        """Sentinel-2 top-of-atmosphere reflectance x 10000, float32 (13, H, W)."""
        name = f"S2{self._suffix}"
        return _read(self._dir / name / f"{chip_id}_{name}.tif").astype(np.float32)

    def label(self, chip_id: str) -> np.ndarray:
        """Water label, int8 (H, W): -1 no data, 0 not water, 1 water."""
        name = WEAK_LABEL_SOURCES[self.weak_labels] if self.weak else "LabelHand"
        return _read(self._dir / name / f"{chip_id}_{name}.tif")[0].astype(np.int8)

    def otsu_label(self, chip_id: str) -> np.ndarray:
        """Otsu-threshold label shipped with the dataset, int8 (H, W)."""
        name = f"S1OtsuLabel{self._suffix}"
        return _read(self._dir / name / f"{chip_id}_{name}.tif")[0].astype(np.int8)

    def permanent_water(self, chip_id: str) -> np.ndarray:
        """JRC permanent-water mask, bool (H, W). Hand-labeled chips only."""
        if self.weak:
            raise ValueError("the JRC permanent-water mask ships with the hand-labeled chips only")
        return _read(self._dir / "JRCWaterHand" / f"{chip_id}_JRCWaterHand.tif")[0] == 1


def valid_mask(label: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """Pixels used for training and scoring: labeled, with both radar bands present."""
    return (label != NO_DATA) & np.isfinite(s1).all(axis=0)
