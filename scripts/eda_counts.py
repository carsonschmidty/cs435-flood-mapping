"""Exact pixel counts for the EDA of roadmap B1 (water share, no-data rate) and B2 (VV, VH by class).

    python scripts/eda_counts.py                                  # train and valid
    python scripts/eda_counts.py --a8-reference artifacts/a8/local_pixel_stats.json

Reads the hand-labeled GeoTIFFs (S1Hand, LabelHand) one chip at a time and
keeps no pixel table: B1 is a handful of counts per chip and B2 is a fixed
0.1 dB histogram per band and class, so memory stays flat. Every pixel is
counted (no sampling). Only the train and valid splits are allowed: the test
chips and the held-out Bolivia event must not shape modelling decisions.

With --a8-reference, the valid-pixel and water counts are checked chip by chip
against the A8 local reference (scripts/pixel_stats_local.py), which applies
the same floodmap.data.valid_mask rule.

Writes CSV files and provenance.json to --out; scripts/plot_eda.py draws the
figures from them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from floodmap.data import SPLIT_DIR, SPLIT_FILES, ChipReader, data_root, split_chips
from floodmap.eda import (
    COUNT_FIELDS, HIST_HI, HIST_LO, HIST_STEP, ClassHistograms, add_rates, best_threshold, chip_counts, edge_index,
    histogram_rows, otsu_threshold, overlap, score_threshold, summary_rows, total_counts,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "artifacts" / "eda"
ALLOWED_SPLITS = ("train", "valid")
# The split whose histograms choose the reference cut-offs; the others are scored with them.
PRIMARY_SPLIT = "train"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def portable(path: Path) -> str:
    """A path for the provenance record: relative to the repository, or only the file name outside it."""
    path = path.resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def check_a8(path: Path, chips: dict[str, list[dict]]) -> dict:
    """Compare valid-pixel and water counts with the A8 local reference, chip by chip."""
    reference = json.loads(path.read_text())
    if reference.get("format") != "floodmap-pixel-stats/1":
        raise SystemExit(f"{path} is not an A8 pixel-stats file")
    mismatches, compared = [], 0
    for split, rows in chips.items():
        if split not in reference["splits"]:
            mismatches.append(f"{split}: not in the A8 reference")
            continue
        theirs = {r["chip_id"]: r for r in reference["splits"][split]["per_chip"]}
        for row in rows:
            other = theirs.pop(row["chip_id"], None)
            if other is None:
                mismatches.append(f"{split}/{row['chip_id']}: not in the A8 reference")
            elif (row["valid"], row["water"]) != (other["rows"], other["water"]):
                mismatches.append(f"{split}/{row['chip_id']}: valid {row['valid']} vs {other['rows']}, "
                                  f"water {row['water']} vs {other['water']}")
            else:
                compared += 1
        mismatches += [f"{split}/{chip}: only in the A8 reference" for chip in sorted(theirs)]
    return {"file": portable(path), "a8_source_commit": reference["provenance"].get("source_commit"),
            "chips_matched": compared, "mismatches": mismatches}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_root(), help="data root (default: %(default)s)")
    parser.add_argument("--splits", nargs="+", choices=ALLOWED_SPLITS, default=list(ALLOWED_SPLITS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: %(default)s)")
    parser.add_argument("--a8-reference", type=Path, help="A8 local_pixel_stats.json to cross-check the counts against")
    args = parser.parse_args()
    if PRIMARY_SPLIT not in args.splits:
        parser.error(f"--splits must include {PRIMARY_SPLIT}: it picks the reference thresholds")

    dirty = git("status", "--porcelain", "--", "floodmap", "scripts")
    if dirty:
        print("WARNING: uncommitted changes in floodmap/ or scripts/; "
              "the recorded commit does not fully describe this run", file=sys.stderr)

    reader = ChipReader(args.root)
    chips, histograms, started = {}, {}, time.monotonic()
    for split in args.splits:
        split_start, rows, hist = time.monotonic(), [], ClassHistograms()
        for chip_id in split_chips(split, args.root):
            label, s1 = reader.label(chip_id), reader.s1(chip_id)
            rows.append(chip_counts(chip_id, label, s1))
            hist.add_chip(label, s1)
        chips[split], histograms[split] = rows, hist
        totals = total_counts(rows)
        print(f"{split}: {totals['chips']} chips, {totals['pixels']:,} pixels, {totals['valid']:,} valid, "
              f"water {totals['water'] / totals['valid']:.2%} of valid, no data {totals['invalid'] / totals['pixels']:.2%}, "
              f"{time.monotonic() - split_start:.1f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    # B1: per chip, per event and per split.
    write_csv(args.out / "b1_chips.csv", [{"split": s, **add_rates(r)} for s, rows in chips.items() for r in rows])
    events = [{"split": s, "event": e, **add_rates(total_counts(r for r in rows if r["event"] == e))}
              for s, rows in chips.items() for e in sorted({r["event"] for r in rows})]
    write_csv(args.out / "b1_events.csv", events)
    write_csv(args.out / "b1_splits.csv", [{"split": s, **add_rates(total_counts(rows))} for s, rows in chips.items()])

    # B2: histograms, summaries, and how well one cut-off separates the classes.
    write_csv(args.out / "b2_histograms.csv", [row for s, h in histograms.items() for row in histogram_rows(s, h)])
    write_csv(args.out / "b2_summary.csv", [row for s, h in histograms.items() for row in summary_rows(s, h)])
    primary = histograms[PRIMARY_SPLIT]
    thresholds = []
    for band in ("vv", "vh"):
        water, dry = primary.hist[band, "water"], primary.hist[band, "not_water"]
        chosen = {"best_iou_on_train": best_threshold(water, dry).threshold_db,
                  "otsu_on_train": otsu_threshold(water, dry)}
        for rule, cut in chosen.items():
            for split, hist in histograms.items():
                w, d = hist.hist[band, "water"], hist.hist[band, "not_water"]
                score = score_threshold(w, d, edge_index(hist.edges, cut))
                thresholds.append({"band": band, "rule": rule, "scored_on": split, **vars(score),
                                   "class_overlap": overlap(w, d)})
    write_csv(args.out / "b2_thresholds.csv", thresholds)

    provenance = {
        "roadmap_steps": ["B1", "B2"],
        "source_commit": git("rev-parse", "HEAD"),
        "source_dirty": bool(dirty),
        "dataset_version": SPLIT_DIR.split("/", 1)[0],
        "inputs": "HandLabeled/S1Hand and HandLabeled/LabelHand GeoTIFFs, read with floodmap.data.ChipReader",
        "split_files_sha256": {s: sha256(args.root / SPLIT_DIR / SPLIT_FILES[s]) for s in args.splits},
        "splits": args.splits,
        "excluded": "test split and the held-out Bolivia event (floodmap.data.HELD_OUT_SPLITS)",
        "events": {s: sorted({r["event"] for r in rows}) for s, rows in chips.items()},
        "events_note": "Sen1Floods11 has 11 hand-labeled events; Bolivia (floodmap.data.HELD_OUT_EVENT) "
                       "is held out and appears in no train or valid chip",
        "sampling": "none: every pixel of every chip in the splits",
        "validity_rule": "floodmap.data.valid_mask: label != -1 and both radar bands finite",
        "b1_denominators": {"water_frac": "valid pixels", "nodata_frac": "all raster pixels, valid or not"},
        "b1_count_fields": list(COUNT_FIELDS),
        "b2_values": "raw S1Hand dB of valid pixels, not clipped to the normalization range",
        "b2_histogram": {"lo_db": HIST_LO, "hi_db": HIST_HI, "step_db": HIST_STEP,
                         "out_of_range": "counted in b2_summary.csv below_range / above_range"},
        "b2_threshold_rule": "water where band < threshold; threshold chosen on train at a bin edge",
        "command": " ".join(["python", "scripts/eda_counts.py",
                             *(portable(Path(a)) if Path(a).is_absolute() else a for a in sys.argv[1:])]),
        "software": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "rasterio")}},
        "seconds": round(time.monotonic() - started, 1),
    }
    if args.a8_reference:
        provenance["a8_cross_check"] = check_a8(args.a8_reference, chips)
        a8 = provenance["a8_cross_check"]
        print(f"A8 cross-check: {a8['chips_matched']} chips match, {len(a8['mismatches'])} mismatches")
        for line in a8["mismatches"][:20]:
            print(f"  {line}")
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 1 if args.a8_reference and provenance["a8_cross_check"]["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
