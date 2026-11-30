"""Write a Parquet pixel table from the hand-labeled GeoTIFF chips, without Spark.

    python scripts/export_pixel_table.py --split train --rows 5000000 --out ~/data/pixels/train
    python scripts/export_pixel_table.py --split valid --out ~/data/pixels/valid

A single-machine stand-in for the Spark preprocessing job, in the same schema
(see floodmap/tabular.py), partitioned by event. Use it to run the tabular
trainers before the Spark pixel table exists, or to check that job's output.

With --rows, pixels are sampled per class; without it every valid pixel is
kept. Only an unsampled table has the true class mix, so anything that is
scored (validation, or the folds of leave-one-event-out) must be unsampled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from floodmap.columns import LABEL_COLUMN
from floodmap.data import HELD_OUT_SPLITS, ChipReader, chip_event, data_root, split_chips
from floodmap.normalize import NormStats
from floodmap.tabular import class_fractions, sample_pixel_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "valid", *HELD_OUT_SPLITS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--optical", action="store_true", help="add the Sentinel-2 water indices")
    parser.add_argument("--rows", type=int, help="sample about this many rows per class share (default: keep all)")
    parser.add_argument("--water-share", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = data_root()
    reader = ChipReader(root)
    chips = split_chips(args.split, root)
    fractions = class_fractions(chips, reader, args.rows, args.water_share) if args.rows else {0: 1.0, 1: 1.0}
    stats = NormStats.load()

    # One event at a time, so an unsampled split never has to fit in memory at once.
    rows = water = 0
    for index, event in enumerate(sorted({chip_event(c) for c in chips})):
        event_chips = [c for c in chips if chip_event(c) == event]
        table = sample_pixel_table(event_chips, reader, stats, fractions, args.optical, args.seed + index)
        partition = args.out / f"event={event}"
        partition.mkdir(parents=True, exist_ok=True)
        table.drop(columns="event").to_parquet(partition / "part-0.parquet", index=False)
        rows, water = rows + len(table), water + int(table[LABEL_COLUMN].sum())
    print(f"{args.split}: {rows:,} rows, water {water / rows:.1%}, fractions {fractions} -> {args.out}")


if __name__ == "__main__":
    main()
