"""Exploratory data analysis of the hand-labeled chips (roadmap B1 and B2).

Every number here is an exact count, built one chip at a time, so no pixel
table has to exist and memory does not grow with the number of chips.

B1  water share and no-data rate. Per chip: all pixels of the raster, the
    unlabeled ones (label -1), the ones without both radar bands, and the
    valid ones of floodmap.data.valid_mask, split into water and not water.
    The no-data rate keeps every pixel of the raster in the denominator; the
    water share is taken over valid pixels, the pixels models see.

B2  VV and VH backscatter by class. Fixed-width histograms of the raw dB
    values (before the training-range clip of floodmap.features) of the valid
    pixels, per band and class, plus exact float64 sums for mean and std. The
    histograms add up across chips, so a Spark job can produce the same counts
    with a sum per bin.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from floodmap.data import NO_DATA, S1_BANDS, chip_event, valid_mask

CLASSES = {0: "not_water", 1: "water"}
COUNT_FIELDS = ("pixels", "unlabeled", "radar_missing", "radar_missing_labeled", "invalid", "valid", "water", "not_water")

# Histogram range in dB. Sentinel-1 GRD backscatter of the hand-labeled chips
# lies inside it; anything outside is counted as under- or overflow, not lost.
HIST_LO, HIST_HI, HIST_STEP = -60.0, 20.0, 0.1


def chip_counts(chip_id: str, label: np.ndarray, s1: np.ndarray) -> dict:
    """B1 counts of one chip. label (H, W), s1 (2, H, W)."""
    if s1.shape[1:] != label.shape:
        raise ValueError(f"{chip_id}: label {label.shape} and radar {s1.shape} differ in size")
    bad = np.setdiff1d(np.unique(label), [NO_DATA, 0, 1])
    if bad.size:
        raise ValueError(f"{chip_id}: label values {bad.tolist()} outside -1, 0, 1")
    unlabeled = label == NO_DATA
    radar_missing = ~np.isfinite(s1).all(axis=0)
    valid = valid_mask(label, s1)
    water = int((valid & (label == 1)).sum())
    counts = {
        "pixels": label.size,
        "unlabeled": int(unlabeled.sum()),
        "radar_missing": int(radar_missing.sum()),
        "radar_missing_labeled": int((radar_missing & ~unlabeled).sum()),
        "invalid": int((~valid).sum()),
        "valid": int(valid.sum()),
        "water": water,
        "not_water": int(valid.sum()) - water,
    }
    assert counts["invalid"] == counts["unlabeled"] + counts["radar_missing_labeled"]
    return {"chip_id": chip_id, "event": chip_event(chip_id), **counts}


def add_rates(row: dict) -> dict:
    """Water share over valid pixels; no-data rates over every pixel of the rasters."""
    pixels, valid = row["pixels"], row["valid"]
    return {
        **row,
        "water_frac": row["water"] / valid if valid else float("nan"),
        "nodata_frac": row["invalid"] / pixels if pixels else float("nan"),
        "unlabeled_frac": row["unlabeled"] / pixels if pixels else float("nan"),
        "radar_missing_labeled_frac": row["radar_missing_labeled"] / pixels if pixels else float("nan"),
    }


def total_counts(rows: Iterable[Mapping]) -> dict:
    """Sum of the B1 counts of many chips, with the number of chips and of chips without a valid pixel."""
    rows = list(rows)
    return {"chips": len(rows), "chips_without_valid": sum(1 for r in rows if not r["valid"]),
            **{name: sum(int(r[name]) for r in rows) for name in COUNT_FIELDS}}


def bin_edges(lo: float = HIST_LO, hi: float = HIST_HI, step: float = HIST_STEP) -> np.ndarray:
    count = round((hi - lo) / step)
    if not np.isclose(lo + count * step, hi):
        raise ValueError("the histogram range must be a whole number of steps")
    return np.linspace(lo, hi, count + 1)


@dataclass
class BandHistogram:
    """Counts of one band and one class: in-range bins, under- and overflow, exact sums."""

    edges: np.ndarray
    counts: np.ndarray = field(init=False)
    below: int = 0
    above: int = 0
    n: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    lo: float = float("inf")
    hi: float = float("-inf")

    def __post_init__(self) -> None:
        self.counts = np.zeros(len(self.edges) - 1, dtype=np.int64)

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).ravel()
        if not np.isfinite(values).all():
            raise ValueError("histogram values must be finite; apply valid_mask first")
        if not values.size:
            return
        # Bins are [left, right) except the last, which also holds the top edge (numpy's convention).
        self.counts += np.histogram(values, bins=self.edges)[0]
        self.below += int((values < self.edges[0]).sum())
        self.above += int((values > self.edges[-1]).sum())
        self.n += values.size
        self.total += float(values.sum())
        self.total_sq += float(np.square(values).sum())
        self.lo, self.hi = min(self.lo, float(values.min())), max(self.hi, float(values.max()))

    def merge(self, other: BandHistogram) -> None:
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("cannot merge histograms with different bins")
        self.counts += other.counts
        self.below, self.above, self.n = self.below + other.below, self.above + other.above, self.n + other.n
        self.total, self.total_sq = self.total + other.total, self.total_sq + other.total_sq
        self.lo, self.hi = min(self.lo, other.lo), max(self.hi, other.hi)

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else float("nan")

    @property
    def std(self) -> float:
        """Population standard deviation."""
        if not self.n:
            return float("nan")
        return float(np.sqrt(max(self.total_sq / self.n - self.mean ** 2, 0.0)))

    def quantile(self, q: float) -> float:
        """Quantile read off the histogram, linear within a bin; exact to one bin width."""
        if not self.n:
            return float("nan")
        cumulative = np.concatenate([[self.below], self.below + np.cumsum(self.counts)])
        target = q * self.n
        if target <= self.below:
            return self.lo
        if target > cumulative[-1]:
            return self.hi
        i = int(np.searchsorted(cumulative, target)) - 1  # bin i holds the target
        inside = self.counts[i]
        return float(self.edges[i] + (target - cumulative[i]) / inside * (self.edges[i + 1] - self.edges[i]))


class ClassHistograms:
    """B2 accumulator: one BandHistogram per (band, class) over valid pixels."""

    def __init__(self, edges: np.ndarray | None = None) -> None:
        self.edges = bin_edges() if edges is None else edges
        self.hist = {(band, name): BandHistogram(self.edges) for band in S1_BANDS for name in CLASSES.values()}

    def add_pixels(self, s1_values: np.ndarray, label: np.ndarray) -> None:
        """Valid pixels only: s1_values (2, N) ordered VV, VH, label (N,) of 0 and 1."""
        if s1_values.shape != (len(S1_BANDS), label.size):
            raise ValueError(f"inconsistent pixel arrays {s1_values.shape} and {label.shape}")
        if np.setdiff1d(np.unique(label), list(CLASSES)).size:
            raise ValueError("valid pixels must be labeled 0 or 1")
        for b, band in enumerate(S1_BANDS):
            for value, name in CLASSES.items():
                self.hist[band, name].add(s1_values[b, label == value])

    def add_chip(self, label: np.ndarray, s1: np.ndarray) -> None:
        valid = valid_mask(label, s1)
        self.add_pixels(s1[:, valid], label[valid])

    def merge(self, other: ClassHistograms) -> None:
        for key, hist in self.hist.items():
            hist.merge(other.hist[key])


QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def summary_rows(split: str, histograms: ClassHistograms) -> list[dict]:
    rows = []
    for (band, name), h in histograms.hist.items():
        rows.append({"split": split, "band": band, "class": name, "pixels": h.n, "mean_db": h.mean, "std_db": h.std,
                     "min_db": h.lo if h.n else float("nan"),
                     **{f"p{round(q * 100):02d}_db": h.quantile(q) for q in QUANTILES},
                     "max_db": h.hi if h.n else float("nan"), "below_range": h.below, "above_range": h.above})
    return rows


def histogram_rows(split: str, histograms: ClassHistograms) -> list[dict]:
    """Long-format histogram: one row per split, band, class and bin, with the out-of-range counts in the metadata."""
    edges = histograms.edges
    return [{"split": split, "band": band, "class": name, "bin_lo_db": round(float(edges[i]), 6),
             "bin_hi_db": round(float(edges[i + 1]), 6), "pixels": int(h.counts[i])}
            for (band, name), h in histograms.hist.items() for i in range(len(h.counts))]


@dataclass(frozen=True)
class Threshold:
    """A single cut-off 'water where band < threshold dB' and its pixel scores."""

    threshold_db: float
    iou: float
    precision: float
    recall: float
    accuracy: float


def _cumulative(h: BandHistogram) -> np.ndarray:
    """Pixels below each edge (index i: below edges[i]); out-of-range pixels count at the ends."""
    return np.concatenate([[h.below], h.below + np.cumsum(h.counts)])


def score_threshold(water: BandHistogram, dry: BandHistogram, index: int) -> Threshold:
    """Scores of the cut-off at edges[index]; histogram resolution, so exact for pixels off the bin edges."""
    tp = int(_cumulative(water)[index])
    fp = int(_cumulative(dry)[index])
    fn, tn = water.n - tp, dry.n - fp
    union = tp + fp + fn
    return Threshold(
        threshold_db=float(water.edges[index]),
        iou=tp / union if union else float("nan"),
        precision=tp / (tp + fp) if tp + fp else float("nan"),
        recall=tp / water.n if water.n else float("nan"),
        accuracy=(tp + tn) / (water.n + dry.n) if water.n + dry.n else float("nan"),
    )


def best_threshold(water: BandHistogram, dry: BandHistogram) -> Threshold:
    """The bin edge that maximizes water IoU when pixels darker than it are called water."""
    tp, fp = _cumulative(water), _cumulative(dry)
    union = tp + fp + (water.n - tp)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, -1.0)
    return score_threshold(water, dry, int(np.argmax(iou)))


def edge_index(edges: np.ndarray, threshold_db: float) -> int:
    index = int(np.argmin(np.abs(edges - threshold_db)))
    if not np.isclose(edges[index], threshold_db):
        raise ValueError(f"{threshold_db} dB is not a bin edge")
    return index


def otsu_threshold(water: BandHistogram, dry: BandHistogram) -> float:
    """Otsu's cut-off on the two classes' pooled histogram, ignoring the labels."""
    counts = (water.counts + dry.counts).astype(np.float64)
    centres = (water.edges[:-1] + water.edges[1:]) / 2
    weight = np.cumsum(counts)
    total = weight[-1]
    if not total:
        return float("nan")
    mean_cum = np.cumsum(counts * centres)
    with np.errstate(invalid="ignore", divide="ignore"):
        between = (mean_cum[-1] * weight / total - mean_cum) ** 2 / (weight * (total - weight))
    between = np.nan_to_num(between, nan=-1.0, posinf=-1.0)
    return float(water.edges[int(np.argmax(between)) + 1])


def overlap(water: BandHistogram, dry: BandHistogram) -> float:
    """Overlap of the two class distributions on the shared bins: 0 fully separate, 1 identical."""
    if not water.n or not dry.n:
        return float("nan")
    return float(np.minimum(water.counts / water.n, dry.counts / dry.n).sum())


# --- Mergeable records -------------------------------------------------------
# A chip's histograms as plain rows, so a distributed job can add them up with
# group-by sums and rebuild the same ClassHistograms on the driver. Bin -1 holds
# the pixels below the histogram range and bin len(edges) - 1 those above it.

BIN_COLUMNS = ("band", "class", "bin", "pixels")
MOMENT_COLUMNS = ("band", "class", "n", "total", "total_sq", "lo", "hi")


def histogram_records(histograms: ClassHistograms) -> list[dict]:
    """Non-zero bins of every (band, class), out-of-range pixels included."""
    rows = []
    for (band, name), h in histograms.hist.items():
        above = len(h.counts)
        for index in np.flatnonzero(h.counts):
            rows.append({"band": band, "class": name, "bin": int(index), "pixels": int(h.counts[index])})
        for index, pixels in ((-1, h.below), (above, h.above)):
            if pixels:
                rows.append({"band": band, "class": name, "bin": index, "pixels": int(pixels)})
    return rows


def moment_records(histograms: ClassHistograms) -> list[dict]:
    """Count, sum, sum of squares, minimum and maximum of every (band, class) that has pixels."""
    return [{"band": band, "class": name, "n": h.n, "total": h.total, "total_sq": h.total_sq, "lo": h.lo, "hi": h.hi}
            for (band, name), h in histograms.hist.items() if h.n]


def histograms_from_records(bins: Iterable[Mapping], moments: Iterable[Mapping],
                            edges: np.ndarray | None = None) -> ClassHistograms:
    """Rebuild ClassHistograms from summed bin and moment records (one row per key, or several to add up)."""
    result = ClassHistograms(edges)
    for row in bins:
        h = result.hist[row["band"], row["class"]]
        index = int(row["bin"])
        if index == -1:
            h.below += int(row["pixels"])
        elif index == len(h.counts):
            h.above += int(row["pixels"])
        elif 0 <= index < len(h.counts):
            h.counts[index] += int(row["pixels"])
        else:
            raise ValueError(f"bin {index} is outside the {len(h.counts)} histogram bins")
    for row in moments:
        h = result.hist[row["band"], row["class"]]
        h.n += int(row["n"])
        h.total += float(row["total"])
        h.total_sq += float(row["total_sq"])
        h.lo, h.hi = min(h.lo, float(row["lo"])), max(h.hi, float(row["hi"]))
    for (band, name), h in result.hist.items():
        if h.counts.sum() + h.below + h.above != h.n:
            raise ValueError(f"{band}/{name}: bins hold {h.counts.sum() + h.below + h.above} pixels, moments {h.n}")
    return result


# --- Output tables -----------------------------------------------------------

TABLES = ("b1_chips.csv", "b1_events.csv", "b1_splits.csv", "b2_histograms.csv", "b2_summary.csv", "b2_thresholds.csv")
# The split whose histograms choose the reference cut-offs; the other splits are scored at them, never retuned.
PRIMARY_SPLIT = "train"


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def threshold_rows(histograms: Mapping[str, ClassHistograms], primary: str = PRIMARY_SPLIT) -> list[dict]:
    """Cut-offs chosen on the primary split only, each scored on every split at that same cut."""
    rows = []
    for band in S1_BANDS:
        water, dry = histograms[primary].hist[band, "water"], histograms[primary].hist[band, "not_water"]
        chosen = {f"best_iou_on_{primary}": best_threshold(water, dry).threshold_db,
                  f"otsu_on_{primary}": otsu_threshold(water, dry)}
        for rule, cut in chosen.items():
            for split, hist in histograms.items():
                w, d = hist.hist[band, "water"], hist.hist[band, "not_water"]
                score = score_threshold(w, d, edge_index(hist.edges, cut))
                rows.append({"band": band, "rule": rule, "scored_on": split, **vars(score), "class_overlap": overlap(w, d)})
    return rows


def write_tables(out: Path, chips: Mapping[str, list[dict]], histograms: Mapping[str, ClassHistograms]) -> None:
    """The B1 and B2 CSV files, from per-chip B1 counts and per-split B2 histograms.

    Chip rows are written in the order given; pass them in split-file order so
    that two runs can be compared line by line.
    """
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "b1_chips.csv", [{"split": s, **add_rates(r)} for s, rows in chips.items() for r in rows])
    write_csv(out / "b1_events.csv", [{"split": s, "event": e, **add_rates(total_counts(r for r in rows if r["event"] == e))}
                                      for s, rows in chips.items() for e in sorted({r["event"] for r in rows})])
    write_csv(out / "b1_splits.csv", [{"split": s, **add_rates(total_counts(rows))} for s, rows in chips.items()])
    write_csv(out / "b2_histograms.csv", [row for s, h in histograms.items() for row in histogram_rows(s, h)])
    write_csv(out / "b2_summary.csv", [row for s, h in histograms.items() for row in summary_rows(s, h)])
    write_csv(out / "b2_thresholds.csv", threshold_rows(histograms))
