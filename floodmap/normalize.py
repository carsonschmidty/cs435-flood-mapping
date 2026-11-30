"""Outlier clipping and standardization, with statistics from the training split only.

Each band is clipped to its 0.1-99.9 percentile range and then standardized.
The statistics are written to artifacts/norm_stats.json so the Spark pipeline,
both models and the dashboard all apply the same numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from floodmap.data import S1_BANDS, S2_BANDS, ChipReader, valid_mask

STATS_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "norm_stats.json"
CLIP_PERCENTILES = (0.1, 99.9)


@dataclass(frozen=True)
class BandStats:
    """Per-band clip range and post-clip mean and standard deviation, each of shape (C,)."""

    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def clip(self, x: np.ndarray) -> np.ndarray:
        """Clip a (C, H, W) array to the per-band range. NaN stays NaN."""
        return np.clip(x, self.lo[:, None, None], self.hi[:, None, None])

    def standardize(self, x: np.ndarray) -> np.ndarray:
        return (self.clip(x) - self.mean[:, None, None]) / self.std[:, None, None]

    @classmethod
    def fit(cls, samples: np.ndarray) -> "BandStats":
        """Fit from finite samples of shape (C, N)."""
        lo, hi = np.percentile(samples, CLIP_PERCENTILES, axis=1)
        clipped = np.clip(samples, lo[:, None], hi[:, None])
        return cls(*(a.astype(np.float32) for a in (lo, hi, clipped.mean(axis=1), clipped.std(axis=1))))

    def to_json(self, bands: tuple[str, ...]) -> dict:
        return {
            band: {"lo": float(self.lo[i]), "hi": float(self.hi[i]), "mean": float(self.mean[i]), "std": float(self.std[i])}
            for i, band in enumerate(bands)
        }

    @classmethod
    def from_json(cls, obj: dict, bands: tuple[str, ...]) -> "BandStats":
        return cls(*(np.array([obj[b][key] for b in bands], dtype=np.float32) for key in ("lo", "hi", "mean", "std")))


@dataclass(frozen=True)
class NormStats:
    s1: BandStats
    s2: BandStats | None = None

    def save(self, path: Path = STATS_PATH, **meta) -> None:
        payload = {"clip_percentiles": list(CLIP_PERCENTILES), **meta, "s1": self.s1.to_json(S1_BANDS)}
        if self.s2 is not None:
            payload["s2"] = self.s2.to_json(S2_BANDS)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path = STATS_PATH) -> "NormStats":
        obj = json.loads(path.read_text())
        s2 = BandStats.from_json(obj["s2"], S2_BANDS) if "s2" in obj else None
        return cls(BandStats.from_json(obj["s1"], S1_BANDS), s2)


def compute_stats(
    chip_ids: list[str], reader: ChipReader, with_s2: bool = True, pixels_per_chip: int = 20_000, seed: int = 0
) -> NormStats:
    """Fit statistics on a seeded random sample of valid pixels from each chip."""
    rng = np.random.default_rng(seed)
    s1_samples, s2_samples = [], []
    for chip_id in chip_ids:
        s1 = reader.s1(chip_id)
        rows, cols = np.nonzero(valid_mask(reader.label(chip_id), s1))
        if rows.size == 0:
            continue
        keep = rng.choice(rows.size, size=min(pixels_per_chip, rows.size), replace=False)
        s1_samples.append(s1[:, rows[keep], cols[keep]])
        if with_s2:
            s2_samples.append(reader.s2(chip_id)[:, rows[keep], cols[keep]])
    s1_stats = BandStats.fit(np.concatenate(s1_samples, axis=1))
    s2_stats = BandStats.fit(np.concatenate(s2_samples, axis=1)) if with_s2 else None
    return NormStats(s1_stats, s2_stats)
