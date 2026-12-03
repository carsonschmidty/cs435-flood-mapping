"""Write the event, date and centre (longitude, latitude) of every hand-labeled chip.

    python scripts/chip_metadata.py

Reads the four hand-labeled split files (Bolivia included), the dataset's
metadata GeoJSON and one GeoTIFF per chip, and writes artifacts/chips.csv for
the dashboard map. LabelHand is the default raster because every hand-labeled
chip has one and it is the smallest; use --layer S1Hand to read the radar chips.

Chips that cannot be located, matched to an event or dated are kept with empty
values and listed; the exit status is 1 if there are any.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from floodmap.data import SPLIT_FILES, data_root, split_chips
from floodmap.locations import CHIPS_PATH, HAND_LAYERS, METADATA_FILE, build_chip_table, hand_tif_path, load_events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_root(), help="data root (default: %(default)s)")
    parser.add_argument("--layer", choices=HAND_LAYERS, default="LabelHand", help="raster whose bounds give the centre")
    parser.add_argument("--out", type=Path, default=CHIPS_PATH, help="output CSV (default: %(default)s)")
    args = parser.parse_args()

    splits = {split: split_chips(split, args.root) for split in SPLIT_FILES}
    events = load_events(args.root / METADATA_FILE)
    table, issues = build_chip_table(splits, hand_tif_path(args.root, args.layer), events)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    print(f"wrote {len(table)} chips to {args.out}")
    for split, count in table["split"].value_counts(sort=False).items():
        print(f"  {split}: {count}")
    matched = table["metadata_match"].eq("footprint")
    for (event, location), count in table[matched].groupby(["event", "metadata_location"]).size().items():
        print(f"  {count} {event} chips matched by footprint to metadata event {location}")
    unused = sorted({e.location for e in events} - set(table["metadata_location"].dropna()))
    if unused:
        print(f"  metadata events without hand-labeled chips: {', '.join(unused)}")

    errors = issues[issues["severity"] == "error"]
    for row in issues.itertuples():
        print(f"{row.severity.upper()} {row.chip_id}: {row.problem}", file=sys.stderr)
    located = table[["lon", "lat"]].notna().all(axis=1).sum()
    print(f"{located}/{len(table)} chips located; {errors['chip_id'].nunique()} with errors, "
          f"{len(issues) - len(errors)} warnings")
    return 1 if len(errors) else 0


if __name__ == "__main__":
    sys.exit(main())
