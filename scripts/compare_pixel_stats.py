"""Compare the local reference with the Spark table's statistics (roadmap A8).

    python scripts/compare_pixel_stats.py artifacts/a8/local_pixel_stats.json artifacts/a8/spark_pixel_stats.json

Counts must match exactly and feature means must agree within 1e-4, for each
split, each event and each chip. Exit status 1 if anything differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from floodmap.pixel_stats import MEAN_TOLERANCE, compare, load


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("local", type=Path)
    parser.add_argument("spark", type=Path)
    parser.add_argument("--tolerance", type=float, default=MEAN_TOLERANCE)
    args = parser.parse_args()

    local, spark = load(args.local), load(args.spark)
    errors, warnings = compare(local, spark, args.tolerance)
    for split, totals in local["splits"].items():
        other = spark["splits"].get(split, {})
        print(f"{split}: local {totals['rows']:,} rows / {totals['water']:,} water; "
              f"spark {other.get('rows', 0):,} rows / {other.get('water', 0):,} water")
    for message in warnings:
        print(f"WARNING {message}")
    for message in errors:
        print(f"MISMATCH {message}")
    print("PASS" if not errors else f"FAIL: {len(errors)} differences")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
