"""Single-machine reference counts and feature means for the A8 Spark check.

    python scripts/pixel_stats_local.py                      # train and valid
    python scripts/pixel_stats_local.py --splits train --out /tmp/train.json

Reads the hand-labeled GeoTIFFs one chip at a time and keeps every valid pixel
(no sampling), so the totals are those of an unsampled
scripts/export_pixel_table.py table without writing it. Needs S1Hand, LabelHand
and JRCWaterHand under the data root. Records the source commit, the
normalization file's hash, the split files' hashes and the options used.
Compare with scripts/compare_pixel_stats.py.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from floodmap.data import SPLIT_DIR, SPLIT_FILES, ChipReader, data_root, split_chips
from floodmap.normalize import STATS_PATH, NormStats
from floodmap.pixel_stats import artifact, check_split_lists, local_chip_records, save

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "artifacts" / "a8" / "local_pixel_stats.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_root(), help="data root (default: %(default)s)")
    parser.add_argument("--splits", nargs="+", choices=("train", "valid"), default=["train", "valid"])
    parser.add_argument("--stats", type=Path, default=STATS_PATH, help="normalization statistics (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON (default: %(default)s)")
    args = parser.parse_args()

    dirty = git("status", "--porcelain", "--", "floodmap", "scripts", "artifacts/norm_stats.json")
    if dirty:
        print("WARNING: uncommitted changes in floodmap/, scripts/ or norm_stats.json; "
              "the recorded commit does not fully describe this run", file=sys.stderr)

    chips = {split: split_chips(split, args.root) for split in args.splits}
    check_split_lists(chips)
    reader, stats = ChipReader(args.root), NormStats.load(args.stats)

    records, started = {}, time.monotonic()
    for split, chip_ids in chips.items():
        split_start = time.monotonic()
        records[split] = list(local_chip_records(chip_ids, reader, stats))
        rows = sum(r["rows"] for r in records[split])
        water = sum(r["water"] for r in records[split])
        print(f"{split}: {len(chip_ids)} chips, {rows:,} rows, water {water:,} ({water / max(rows, 1):.1%}), "
              f"{time.monotonic() - split_start:.1f}s", flush=True)

    provenance = {
        "source_commit": git("rev-parse", "HEAD"),
        "source_dirty": bool(dirty),
        "norm_stats_path": str(args.stats.resolve().relative_to(REPO)) if args.stats.resolve().is_relative_to(REPO) else str(args.stats),
        "norm_stats_sha256": sha256(args.stats),
        "dataset_version": SPLIT_DIR.split("/", 1)[0],
        "split_files_sha256": {split: sha256(args.root / SPLIT_DIR / SPLIT_FILES[split]) for split in args.splits},
        "optical": False,
        "sampling": "none: every valid pixel",
        "validity_rule": "floodmap.data.valid_mask: label != -1 and both radar bands finite",
        "command": " ".join(["python", "scripts/pixel_stats_local.py", *sys.argv[1:]]),
        "software": {"python": platform.python_version(),
                     **{name: version(name) for name in ("numpy", "scipy", "rasterio")}},
        "seconds": round(time.monotonic() - started, 1),
    }
    # The local side cannot produce duplicate pixels or bad labels (chip_record_from_pixels refuses them).
    checks = {"duplicate_pixels": 0, "schema_problems": 0, "null_keys": 0, "bad_labels": 0}
    save(artifact("local-geotiff", records, provenance, checks), args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
