"""Check that two runs of the B1/B2 EDA wrote the same tables (e.g. local vs Spark).

    python scripts/compare_eda.py artifacts/eda results/eda_spark

Rows are matched by their key columns, not by line order. Every count must be
equal; every other number must agree within --tolerance (relative, default
1e-9 after the CSV's six significant digits, so in practice equal). Exits 1 on
any difference and prints what differs.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

from floodmap.eda import COUNT_FIELDS, TABLES

KEYS = {
    "b1_chips.csv": ("split", "chip_id"),
    "b1_events.csv": ("split", "event"),
    "b1_splits.csv": ("split",),
    "b2_histograms.csv": ("split", "band", "class", "bin_lo_db"),
    "b2_summary.csv": ("split", "band", "class"),
    "b2_thresholds.csv": ("band", "rule", "scored_on"),
}
EXACT = {*COUNT_FIELDS, "chips", "chips_without_valid", "event", "pixels", "below_range", "above_range", "bin_hi_db"}


def compare_table(name: str, a: pd.DataFrame, b: pd.DataFrame, tolerance: float, limit: int = 10) -> list[str]:
    if list(a.columns) != list(b.columns):
        return [f"{name}: columns differ: {list(a.columns)} vs {list(b.columns)}"]
    keys = list(KEYS[name])
    a, b = a.set_index(keys), b.set_index(keys)
    errors = [f"{name}: {k} only in the first" for k in sorted(set(a.index) - set(b.index))[:limit]]
    errors += [f"{name}: {k} only in the second" for k in sorted(set(b.index) - set(a.index))[:limit]]
    if a.index.duplicated().any() or b.index.duplicated().any():
        errors.append(f"{name}: duplicate keys")
    common = a.index.intersection(b.index)
    for column in a.columns:
        x, y = a.loc[common, column], b.loc[common, column]
        if column in EXACT or not pd.api.types.is_float_dtype(x):
            bad = [(k, p, q) for k, p, q in zip(common, x, y) if not (p == q or (_nan(p) and _nan(q)))]
        else:
            bad = [(k, p, q) for k, p, q in zip(common, x, y)
                   if not ((_nan(p) and _nan(q)) or math.isclose(p, q, rel_tol=tolerance, abs_tol=tolerance))]
        errors += [f"{name}: {k} {column} {p!r} vs {q!r}" for k, p, q in bad[:limit]]
        if len(bad) > limit:
            errors.append(f"{name}: {len(bad) - limit} more differences in {column}")
    return errors


def _nan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)


def compare_dirs(first: Path, second: Path, tolerance: float = 1e-9) -> list[str]:
    errors = []
    for name in TABLES:
        missing = [str(d / name) for d in (first, second) if not (d / name).is_file()]
        if missing:
            errors += [f"missing {path}" for path in missing]
            continue
        errors += compare_table(name, pd.read_csv(first / name), pd.read_csv(second / name), tolerance)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    errors = compare_dirs(args.first, args.second, args.tolerance)
    for line in errors:
        print(line)
    rows = sum(len(pd.read_csv(args.first / name)) for name in TABLES if (args.first / name).is_file())
    print(f"{'MISMATCH' if errors else 'MATCH'}: {len(TABLES)} tables, {rows:,} rows in {args.first}, "
          f"{len(errors)} difference(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
