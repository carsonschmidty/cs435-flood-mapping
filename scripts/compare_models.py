"""Print a Markdown table comparing every run under results/ on the validation chips.

    python scripts/compare_models.py

Reads each results/<run>/metrics.json, so new models show up as soon as they
write one in the same format.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    rows = []
    for path in sorted(RESULTS.glob("*/metrics.json")):
        metrics = json.loads(path.read_text())
        valid = metrics.get("valid")
        if not valid:
            continue
        best = valid["at_best_threshold"]
        # Runs that output hard labels (no probability) have no threshold to tune.
        threshold = f"{valid['best_threshold']:.2f}" if "threshold_sweep" in valid else "n/a"
        rows.append((best["iou"], path.parent.name, valid["at_0.5"]["iou"], threshold, best, valid["flood_area_mae_at_best_threshold"]))

    print("| Run | IoU | Precision | Recall | Threshold | IoU at 0.5 | Flooded-area error |")
    print("|---|---|---|---|---|---|---|")
    for iou, name, iou_half, threshold, best, area_error in sorted(rows, reverse=True):
        print(f"| `{name}` | {iou:.3f} | {best['precision']:.3f} | {best['recall']:.3f} | {threshold} | {iou_half:.3f} | {area_error:.3f} |")


if __name__ == "__main__":
    main()
