"""Scoring shared by every model: water IoU, precision, recall and per-chip flooded area.

A model is scored from its per-pixel water probabilities. Counts are kept per
chip and per decision threshold, so one pass gives the pooled metrics, the
per-event breakdown, the best threshold and the per-chip triage table.

IoU here is pooled over pixels: TP / (TP + FP + FN) for the water class, summed
over all scored chips. It is not an average of per-chip IoUs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from floodmap.data import ChipReader, chip_event, valid_mask

THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


@dataclass(frozen=True)
class Confusion:
    """Water-class confusion counts over valid pixels."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def iou(self) -> float:
        return ratio(self.tp, self.tp + self.fp + self.fn)

    @property
    def precision(self) -> float:
        return ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def accuracy(self) -> float:
        return ratio(self.tp + self.tn, self.tp + self.fp + self.fn + self.tn)

    def as_dict(self) -> dict:
        return {
            "iou": self.iou,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
        }


def _counts_at_or_above(prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """For each threshold, how many probabilities are >= it."""
    bins = np.searchsorted(thresholds, prob, side="right")  # number of thresholds <= p
    hist = np.bincount(bins, minlength=len(thresholds) + 1)
    return hist[::-1].cumsum()[::-1][1:]


@dataclass
class ChipScores:
    """Accumulates per-chip counts at every threshold. A chip may be added in several pieces."""

    thresholds: np.ndarray = field(default_factory=lambda: THRESHOLDS.copy())
    _chips: dict = field(default_factory=dict)

    def add(self, chip_id: str, prob: np.ndarray, label: np.ndarray, permanent: np.ndarray | None = None) -> None:
        """Add valid pixels of one chip: water probability, 0/1 label, permanent-water flag."""
        prob = np.asarray(prob, dtype=np.float64).ravel()
        water = np.asarray(label).ravel() == 1
        flood = ~np.asarray(permanent, dtype=bool).ravel() if permanent is not None else np.ones_like(water)
        clipped = np.clip(prob, 1e-7, 1 - 1e-7)
        entropy = -(clipped * np.log2(clipped) + (1 - clipped) * np.log2(1 - clipped))
        self.add_counts(
            chip_id,
            n=prob.size,
            n_water=int(water.sum()),
            n_flood=int((water & flood).sum()),
            tp=_counts_at_or_above(prob[water], self.thresholds),
            fp=_counts_at_or_above(prob[~water], self.thresholds),
            pred_flood=_counts_at_or_above(prob[flood], self.thresholds),
            entropy=float(entropy.sum()),
        )

    def add_counts(self, chip_id: str, *, n: int, n_water: int, n_flood: int, tp, fp, pred_flood, entropy: float) -> None:
        """Add counts that were aggregated elsewhere, e.g. by a Spark groupBy.

        tp, fp and pred_flood hold one count per threshold: water pixels, dry
        pixels and non-permanent-water pixels with probability >= the threshold.
        """
        piece = {
            "n": int(n),
            "n_water": int(n_water),
            "n_flood": int(n_flood),
            "tp": np.asarray(tp, dtype=np.int64),
            "fp": np.asarray(fp, dtype=np.int64),
            "pred_flood": np.asarray(pred_flood, dtype=np.int64),
            "entropy": float(entropy),
        }
        seen = self._chips.get(chip_id)
        self._chips[chip_id] = piece if seen is None else {key: seen[key] + piece[key] for key in piece}

    def _index(self, threshold: float) -> int:
        index = int(np.argmin(np.abs(self.thresholds - threshold)))
        if abs(self.thresholds[index] - threshold) > 1e-9:
            raise ValueError(f"threshold {threshold} was not scored; available: {self.thresholds.tolist()}")
        return index

    def _confusion(self, chip_ids: Iterable[str], k: int) -> Confusion:
        chips = [self._chips[c] for c in chip_ids]
        tp = sum(int(c["tp"][k]) for c in chips)
        fp = sum(int(c["fp"][k]) for c in chips)
        n_water = sum(c["n_water"] for c in chips)
        n = sum(c["n"] for c in chips)
        return Confusion(tp=tp, fp=fp, fn=n_water - tp, tn=n - n_water - fp)

    def pooled(self, threshold: float = 0.5) -> Confusion:
        return self._confusion(self._chips, self._index(threshold))

    def per_event(self, threshold: float = 0.5) -> dict[str, Confusion]:
        k = self._index(threshold)
        events = sorted({chip_event(c) for c in self._chips})
        return {e: self._confusion([c for c in self._chips if chip_event(c) == e], k) for e in events}

    def best_threshold(self) -> float:
        """Threshold with the highest pooled IoU. Choose it on validation chips only."""
        ious = [self._confusion(self._chips, k).iou for k in range(len(self.thresholds))]
        return float(self.thresholds[int(np.nanargmax(ious))])

    def chip_table(self, threshold: float = 0.5) -> pd.DataFrame:
        """One row per chip: true and predicted water and flood area, and mean uncertainty.

        Flood pixels are water pixels outside the JRC permanent-water mask.
        mean_entropy is the mean binary entropy of the predicted probabilities
        in bits (0 = certain, 1 = coin flip) and drives the review flag.
        """
        k = self._index(threshold)
        rows = []
        for chip_id, c in self._chips.items():
            tp, fp = int(c["tp"][k]), int(c["fp"][k])
            rows.append(
                {
                    "chip_id": chip_id,
                    "event": chip_event(chip_id),
                    "valid_px": c["n"],
                    "true_water_px": c["n_water"],
                    "pred_water_px": tp + fp,
                    "true_flood_px": c["n_flood"],
                    "pred_flood_px": int(c["pred_flood"][k]),
                    "true_flood_frac": ratio(c["n_flood"], c["n"]),
                    "pred_flood_frac": ratio(int(c["pred_flood"][k]), c["n"]),
                    "iou": ratio(tp, c["n_water"] + fp),
                    "mean_entropy": ratio(c["entropy"], c["n"]),
                }
            )
        return pd.DataFrame(rows)

    def summary(self, threshold: float | None = None) -> dict:
        """Summarize the selected threshold, or use a fixed one for hard labels."""
        best = self.best_threshold() if threshold is None else threshold
        table = self.chip_table(best)
        area_error = (table["pred_flood_frac"] - table["true_flood_frac"]).abs()
        return {
            "chips": len(self._chips),
            "valid_pixels": int(sum(c["n"] for c in self._chips.values())),
            "water_fraction": ratio(sum(c["n_water"] for c in self._chips.values()), sum(c["n"] for c in self._chips.values())),
            "at_0.5": self.pooled(0.5).as_dict(),
            "best_threshold": best,
            "at_best_threshold": self.pooled(best).as_dict(),
            "per_event_at_best_threshold": {e: c.as_dict() for e, c in self.per_event(best).items()},
            "flood_area_mae_at_best_threshold": float(area_error.mean()),
            "threshold_sweep": {
                f"{t:.2f}": self.pooled(float(t)).iou for t in self.thresholds
            },
        }


def score_chips(predictions: Iterable[tuple[str, np.ndarray]], reader: ChipReader) -> ChipScores:
    """Score (chip id, water probability map) pairs against the hand labels.

    Only valid pixels count: labeled, with both radar bands present.
    """
    scores = ChipScores()
    for chip_id, prob in predictions:
        label = reader.label(chip_id)
        valid = valid_mask(label, reader.s1(chip_id))
        scores.add(chip_id, prob[valid], label[valid], reader.permanent_water(chip_id)[valid])
    return scores
