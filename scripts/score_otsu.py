"""Score the Otsu-threshold labels that ship with the dataset against the hand labels.

    python scripts/score_otsu.py

This is the reference number every trained model has to beat on the validation
chips. It needs no training: the dataset already contains the Otsu label of
each hand-labeled chip. Pixels the Otsu label marks as no-data count as dry.
"""

from __future__ import annotations

import json
from pathlib import Path

from floodmap.data import ChipReader, data_root, split_chips
from floodmap.metrics import score_chips

OUT = Path(__file__).resolve().parent.parent / "results" / "otsu_baseline"


def main() -> None:
    root = data_root()
    reader = ChipReader(root)
    chips = split_chips("valid", root)
    scores = score_chips(((c, (reader.otsu_label(c) == 1).astype(float)) for c in chips), reader)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = scores.summary()
    summary.pop("threshold_sweep")  # the labels are already binary
    (OUT / "metrics.json").write_text(json.dumps({"model": "otsu", "inputs": "s1", "valid": summary}, indent=2) + "\n")
    scores.chip_table(0.5).to_csv(OUT / "chips_valid.csv", index=False)

    pooled = scores.pooled(0.5)
    print(f"validation  IoU {pooled.iou:.4f}, precision {pooled.precision:.4f}, recall {pooled.recall:.4f}")
    for event, c in scores.per_event(0.5).items():
        print(f"  {event:10s} IoU {c.iou:.4f}  precision {c.precision:.4f}  recall {c.recall:.4f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
