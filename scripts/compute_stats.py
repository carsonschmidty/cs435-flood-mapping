"""Fit clipping and standardization statistics on the hand-labeled training split.

    python scripts/compute_stats.py

Writes artifacts/norm_stats.json. Rerun only if the training split changes.
"""

from __future__ import annotations

import argparse

from floodmap.data import ChipReader, data_root, split_chips
from floodmap.normalize import STATS_PATH, compute_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-s2", action="store_true", help="radar statistics only")
    parser.add_argument("--pixels-per-chip", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = data_root()
    chips = split_chips("train", root)
    stats = compute_stats(chips, ChipReader(root), with_s2=not args.no_s2, pixels_per_chip=args.pixels_per_chip, seed=args.seed)
    stats.save(STATS_PATH, split="train", chips=len(chips), pixels_per_chip=args.pixels_per_chip, seed=args.seed)
    print(f"wrote {STATS_PATH}")
    for band, lo, hi, mean, std in zip(("vv", "vh"), stats.s1.lo, stats.s1.hi, stats.s1.mean, stats.s1.std):
        print(f"  {band}: clip [{lo:.2f}, {hi:.2f}] dB, mean {mean:.2f}, std {std:.2f}")


if __name__ == "__main__":
    main()
