"""Draw the B1 and B2 figures from the CSV files of scripts/eda_counts.py.

    python scripts/plot_eda.py                     # artifacts/eda -> figures/eda

Needs matplotlib (pip install -e ".[eda]"). Reads only the small aggregated
CSV files, so it needs no dataset.

    b1_water_share_by_event.png   water pixels / valid pixels, train vs valid
    b1_nodata_rate_by_event.png   invalid pixels / all pixels, train vs valid
    b2_vv_by_class.png            VV distribution of water and not water (train)
    b2_vh_by_class.png            VH distribution of water and not water (train)
    b2_backscatter_by_class.png   both bands side by side, for slides
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# Categorical slots 1 and 2 of the reference palette; water is blue in every figure.
BLUE, ORANGE = "#257de0", "#f47230"
SPLIT_COLORS = {"train": BLUE, "valid": ORANGE}
CLASS_COLORS = {"water": BLUE, "not_water": ORANGE}
CLASS_NAMES = {"water": "Water", "not_water": "Not water"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BAND_NAMES = {"vv": "VV", "vh": "VH"}
PLOT_RANGE_DB = (-45.0, 5.0)
PLOT_BIN_DB = 0.5

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelcolor": TEXT,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def event_bars(events: pd.DataFrame, splits: pd.DataFrame, column: str, title: str, subtitle: str, path: Path) -> None:
    """Train and valid bars per event, events in train order of the measure, split totals as dashed lines."""
    order = events[events.split == "train"].sort_values(column, ascending=False).event.tolist()
    names = list(SPLIT_COLORS)
    width = 0.8 / len(names)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, split in enumerate(names):
        rows = events[events.split == split].set_index("event").reindex(order)
        if rows[column].isna().all():
            continue
        total = splits.set_index("split").loc[split]
        label = f"{split} (all events {total[column]:.1%}, {int(total.chips)} chips)"
        # 2 px of white between neighbouring bars.
        ax.bar(x + (i - (len(names) - 1) / 2) * width, rows[column], width, color=SPLIT_COLORS[split],
               edgecolor="white", linewidth=1, label=label)
        ax.axhline(total[column], color=SPLIT_COLORS[split], linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_xticks(x, order, rotation=30, ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, None)
    ax.set_title(title, loc="left", pad=24)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=10)
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def class_density(hist: pd.DataFrame, band: str, split: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per-class share of pixels per PLOT_BIN_DB bin within PLOT_RANGE_DB, re-binned from the CSV's finer bins."""
    lo, hi = PLOT_RANGE_DB
    edges = np.arange(lo, hi + PLOT_BIN_DB / 2, PLOT_BIN_DB)
    density = {}
    for name in CLASS_COLORS:
        rows = hist[(hist.band == band) & (hist.split == split) & (hist["class"] == name)]
        centres = (rows.bin_lo_db + rows.bin_hi_db) / 2
        counts, _ = np.histogram(centres, bins=edges, weights=rows.pixels)
        density[name] = counts / rows.pixels.sum()
    return edges, density


def draw_band(ax, hist: pd.DataFrame, summary: pd.DataFrame, thresholds: pd.DataFrame, band: str, split: str) -> None:
    edges, density = class_density(hist, band, split)
    for name, color in CLASS_COLORS.items():
        pixels = int(summary[(summary.split == split) & (summary.band == band) & (summary["class"] == name)].pixels.iloc[0])
        ax.stairs(density[name], edges, color=color, linewidth=2, label=f"{CLASS_NAMES[name]} ({pixels:,} px)")
        ax.stairs(density[name], edges, color=color, fill=True, alpha=0.15)
    cuts = thresholds[(thresholds.band == band) & (thresholds.scored_on == split)].set_index("rule")
    best, otsu = cuts.loc["best_iou_on_train"], cuts.loc["otsu_on_train"]
    ax.axvline(best.threshold_db, color=TEXT, linewidth=1.2,
               label=f"Best single cut {best.threshold_db:.1f} dB (IoU {best.iou:.2f})")
    ax.axvline(otsu.threshold_db, color=MUTED, linewidth=1.2, linestyle="--",
               label=f"Otsu cut {otsu.threshold_db:.1f} dB (IoU {otsu.iou:.2f})")
    ax.set_xlim(*PLOT_RANGE_DB)
    ax.set_ylim(0, max(d.max() for d in density.values()) * 1.12)
    ax.set_xlabel(f"{BAND_NAMES[band]} backscatter (dB)")
    ax.set_ylabel(f"share of class pixels per {PLOT_BIN_DB} dB")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1)


def band_figure(hist: pd.DataFrame, summary: pd.DataFrame, thresholds: pd.DataFrame, band: str, split: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    draw_band(ax, hist, summary, thresholds, band, split)
    ax.set_title(f"{BAND_NAMES[band]} backscatter: water vs not water ({split} split)", loc="left", pad=24)
    ax.text(0, 1.02, "Every valid pixel, each class scaled to 100%. Pixels left of a cut are called water; cuts chosen on train.",
            transform=ax.transAxes, color=MUTED, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=REPO / "artifacts" / "eda", help="CSV folder (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=REPO / "figures" / "eda", help="figure folder (default: %(default)s)")
    parser.add_argument("--b2-split", default="train", help="split drawn in the B2 figures (default: %(default)s)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    events, splits = pd.read_csv(args.data / "b1_events.csv"), pd.read_csv(args.data / "b1_splits.csv")
    event_bars(events, splits, "water_frac", "Water share by flood event",
               "Water pixels / valid pixels (labeled, both radar bands present). Dashed: whole split. 10 events: Bolivia is held out.",
               args.out / "b1_water_share_by_event.png")
    event_bars(events, splits, "nodata_frac", "No-data rate by flood event",
               "Invalid pixels / all raster pixels; almost all are unlabeled (label -1). Dashed: whole split. 10 events: Bolivia is held out.",
               args.out / "b1_nodata_rate_by_event.png")

    hist, thresholds = pd.read_csv(args.data / "b2_histograms.csv"), pd.read_csv(args.data / "b2_thresholds.csv")
    summary = pd.read_csv(args.data / "b2_summary.csv")
    for band in BAND_NAMES:
        band_figure(hist, summary, thresholds, band, args.b2_split, args.out / f"b2_{band}_by_class.png")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, band in zip(axes, BAND_NAMES):
        draw_band(ax, hist, summary, thresholds, band, args.b2_split)
        ax.set_title(f"{BAND_NAMES[band]}", loc="left")
    axes[1].set_ylabel("")
    fig.suptitle(f"Radar backscatter by class ({args.b2_split} split, every valid pixel)", x=0.06, ha="left",
                 fontweight="bold", fontsize=13)
    fig.savefig(args.out / "b2_backscatter_by_class.png")
    plt.close(fig)
    print(f"wrote {sorted(p.name for p in args.out.glob('*.png'))} to {args.out}")


if __name__ == "__main__":
    main()
