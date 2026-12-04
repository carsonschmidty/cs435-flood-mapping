"""Score the Otsu-threshold labels that ship with the dataset against the hand labels.

    python scripts/score_otsu.py

Score train and validation by default. Use --test for the fixed test baseline.
The dataset already contains the Otsu label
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
    parser.add_argument("--out", type=Path)
    parser.add_argument("--test", action="store_true", help="score only the held-out test split with fixed Otsu labels")
    args = parser.parse_args()

    reader = ChipReader(args.root)
    splits = {split: split_chips(split, args.root) for split in ("train", "valid")}
    if args.test:
        splits["test"] = split_chips("test", args.root)
    check_splits(splits)
    if any(not chips for chips in splits.values()):
        parser.error("split manifests must contain chips")
    if args.test:
        splits = {"test": splits["test"]}

    out = args.out or (OUT.with_name("otsu_test") if args.test else OUT)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"model": "otsu", "inputs": "s1"}
    event_rows = []
    for split, chips in splits.items():
        scores = score_chips(((chip, reader.otsu_label(chip) == 1) for chip in chips), reader)
        summary = scores.summary(threshold=0.5)
        summary.pop("threshold_sweep")  # hard labels have no threshold to tune
        metrics[split] = {
            "threshold": 0.5,
            **summary["at_0.5"],
            "per_event": summary["per_event_at_best_threshold"],
            "flood_area_mae": summary["flood_area_mae_at_best_threshold"],
        } if args.test else summary
        chip_table = scores.chip_table()
        chip_table.to_csv(out / f"chips_{split}.csv", index=False)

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
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    filename = "otsu_test_by_event.csv" if args.test else "b4_otsu_by_event.csv"
    pd.DataFrame(event_rows).to_csv(out / filename, index=False, float_format="%.8f")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
