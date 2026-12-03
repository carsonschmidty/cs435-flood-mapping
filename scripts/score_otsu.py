"""Score the Otsu-threshold labels that ship with the dataset against the hand labels.

    python scripts/score_otsu.py

Score train and validation only. The dataset already contains the Otsu label
of each hand-labeled chip. Predictions other than 1 count as dry, including
Otsu no-data on pixels that have a valid hand label and radar.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from floodmap.data import ChipReader, data_root, split_chips
from floodmap.locations import check_splits
from floodmap.metrics import score_chips

OUT = Path(__file__).resolve().parent.parent / "results" / "otsu_baseline"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_root())
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    reader = ChipReader(args.root)
    splits = {split: split_chips(split, args.root) for split in ("train", "valid")}
    check_splits(splits)
    if any(not chips for chips in splits.values()):
        parser.error("train and valid split manifests must both contain chips")

    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {"model": "otsu", "inputs": "s1"}
    event_rows = []
    for split, chips in splits.items():
        scores = score_chips(((chip, reader.otsu_label(chip) == 1) for chip in chips), reader)
        summary = scores.summary(threshold=0.5)
        summary.pop("threshold_sweep")  # hard labels have no threshold to tune
        metrics[split] = summary
        chip_table = scores.chip_table()
        chip_table.to_csv(args.out / f"chips_{split}.csv", index=False)

        pooled = scores.pooled()
        print(f"{split}  IoU {pooled.iou:.4f}, precision {pooled.precision:.4f}, recall {pooled.recall:.4f}")
        chip_counts = chip_table.groupby("event").size()
        for event, c in scores.per_event().items():
            event_rows.append({
                "split": split, "event": event, "chips": chip_counts[event],
                "valid_pixels": c.tp + c.fp + c.fn + c.tn,
                "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn,
                "iou": c.iou, "precision": c.precision, "recall": c.recall,
            })
            print(f"  {event:10s} IoU {c.iou:.4f}  precision {c.precision:.4f}  recall {c.recall:.4f}")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    pd.DataFrame(event_rows).to_csv(args.out / "b4_otsu_by_event.csv", index=False, float_format="%.8f")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
