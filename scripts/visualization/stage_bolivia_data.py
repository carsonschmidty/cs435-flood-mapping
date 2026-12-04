"""Stage the Bolivia rasters and chip metadata needed by the S1 dashboard.

    python scripts/visualization/stage_bolivia_data.py

Reads the Bolivia chip IDs from artifacts/chips.csv and copies only those
chips' Sentinel-1 imagery, hand labels, JRC permanent-water masks, and Otsu
labels from HDFS. Existing raster files are left untouched, so an interrupted
run can be resumed. This does not copy model predictions.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CHIPS = REPO / "artifacts" / "chips.csv"
DEFAULT_OUT = REPO / "data" / "floodmap-dashboard" / "bolivia"
LAYERS = ("S1Hand", "LabelHand", "JRCWaterHand", "S1OtsuLabelHand")


def read_bolivia_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames or not {"chip_id", "split"}.issubset(fieldnames):
            raise ValueError(f"{path} must have chip_id and split columns")
        rows = [row for row in reader if row["split"] == "bolivia"]

    chip_ids = [row["chip_id"] for row in rows]
    if not chip_ids:
        raise ValueError(f"{path} contains no rows with split=bolivia")
    if len(chip_ids) != len(set(chip_ids)):
        raise ValueError(f"{path} contains duplicate Bolivia chip IDs")
    if any(not chip_id.startswith("Bolivia_") for chip_id in chip_ids):
        raise ValueError(f"{path} has a non-Bolivia chip in the Bolivia split")
    return fieldnames, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", type=Path, default=DEFAULT_CHIPS, help="chip metadata CSV (default: %(default)s)")
    parser.add_argument(
        "--hdfs-root",
        help="HDFS HandLabeled directory (default: hdfs:///user/$USER/data/sen1floods11/v1.1/data/flood_events/HandLabeled)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="local dashboard data directory")
    parser.add_argument("--hadoop", default="hadoop", help="Hadoop CLI executable")
    parser.add_argument("--dry-run", action="store_true", help="print copy commands without running them")
    args = parser.parse_args()

    username = os.environ.get("USER")
    hdfs_root = args.hdfs_root or (
        f"hdfs:///user/{username}/data/sen1floods11/v1.1/data/flood_events/HandLabeled"
        if username
        else None
    )
    if not hdfs_root:
        parser.error("set USER or provide --hdfs-root")
    hdfs_root = hdfs_root.rstrip("/")

    fieldnames, rows = read_bolivia_rows(args.chips)
    chips_out = args.out / "chips.csv"
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        with chips_out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    transferred = 0
    for layer in LAYERS:
        layer_out = args.out / layer
        if not args.dry_run:
            layer_out.mkdir(parents=True, exist_ok=True)
        for row in rows:
            chip_id = row["chip_id"]
            filename = f"{chip_id}_{layer}.tif"
            destination = layer_out / filename
            source = f"{hdfs_root}/{layer}/{filename}"
            command = [args.hadoop, "fs", "-get", source, str(layer_out)]
            if destination.is_file():
                print(f"already staged: {destination}")
                continue
            if args.dry_run:
                print(shlex.join(command))
                continue
            subprocess.run(command, check=True)
            if not destination.is_file() or destination.stat().st_size == 0:
                raise OSError(f"Hadoop reported success but the staged file is missing or empty: {destination}")
            transferred += 1

    if args.dry_run:
        print(f"Dry run: listed copies for {len(rows)} chips across {len(LAYERS)} layers.")
    else:
        print(f"Staged {transferred} raster files for {len(rows)} Bolivia chips under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
