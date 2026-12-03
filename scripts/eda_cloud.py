"""Report the training cloud-score quantiles and B3 event shares on train/valid."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from floodmap.data import ChipReader, HELD_OUT_EVENT, chip_event, data_root, split_chips, valid_mask
from floodmap.features import cloud_mask, cloud_scores

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "artifacts" / "eda" / "b3_cloud_by_event.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_root())
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    reader = ChipReader(args.root)
    splits = {split: split_chips(split, args.root) for split in ("train", "valid")}
    ids = [chip for chips in splits.values() for chip in chips]
    if len(ids) != len(set(ids)) or any(chip_event(chip) == HELD_OUT_EVENT for chip in ids):
        raise ValueError("cloud EDA requires disjoint train/valid splits without Bolivia")

    # One bin per integer reflectance value in the 16-bit source rasters.
    histogram = np.zeros((2, 65536), dtype=np.int64)
    totals = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for split, chips in splits.items():
        for chip in chips:
            valid = valid_mask(reader.label(chip), reader.s1(chip))
            s2 = reader.s2(chip)
            totals[split, chip_event(chip)] += (1, valid.sum(), np.count_nonzero(cloud_mask(s2) & valid))
            if split == "train":
                for hist, score in zip(histogram, cloud_scores(s2)):
                    values = score[valid & np.isfinite(score) & (score >= 0)]
                    hist += np.bincount(values.astype(np.intp), minlength=hist.size)

    for name, hist in zip(("min(B2,B3,B4)", "B10"), histogram):
        cumulative = hist.cumsum()
        if cumulative[-1] == 0:
            raise ValueError(f"no training pixels for {name}")
        print(f"train {name} p99: {np.searchsorted(cumulative, np.ceil(0.99 * cumulative[-1]))}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "event", "chips", "valid_pixels", "flagged_pixels", "flagged_share"))
        for (split, event), (chips, valid, flagged) in sorted(totals.items()):
            share = f"{flagged / valid:.8f}" if valid else ""
            writer.writerow((split, event, chips, valid, flagged, share))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
