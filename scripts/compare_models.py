"""Print a Markdown table comparing every run under results/ on the validation chips.

    python scripts/compare_models.py
    python scripts/compare_models.py --seeds             # one row per setting, averaged over seeds
    python scripts/compare_models.py --results ~/runs    # runs kept somewhere else

Reads each <results>/<run>/metrics.json, so new models show up as soon as they
write one in the same format.

With --seeds, runs named <setting>_s<seed> (xgb_hand_s0, xgb_hand_s1, ...) are
reported together as <setting>: the mean over seeds, the standard deviation
and the lowest and highest run. A run without the suffix is a group of one.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED_SUFFIX = re.compile(r"_s\d+$")


def read_runs(results: Path) -> list[dict]:
    runs = []
    for path in sorted(results.glob("*/metrics.json")):
        valid = json.loads(path.read_text()).get("valid")
        if not valid:
            continue
        best = valid["at_best_threshold"]
        runs.append(
            {
                "name": path.parent.name,
                "iou": best["iou"],
                "precision": best["precision"],
                "recall": best["recall"],
                # Runs that output hard labels (no probability) have no threshold to tune.
                "threshold": valid["best_threshold"] if "threshold_sweep" in valid else None,
                "iou_half": valid["at_0.5"]["iou"],
                "area_error": valid["flood_area_mae_at_best_threshold"],
            }
        )
    return runs


def print_runs(runs: list[dict]) -> None:
    print("| Run | IoU | Precision | Recall | Threshold | IoU at 0.5 | Flooded-area error |")
    print("|---|---|---|---|---|---|---|")
    for run in sorted(runs, key=lambda r: r["iou"], reverse=True):
        threshold = "n/a" if run["threshold"] is None else f"{run['threshold']:.2f}"
        print(f"| `{run['name']}` | {run['iou']:.3f} | {run['precision']:.3f} | {run['recall']:.3f} | {threshold} "
              f"| {run['iou_half']:.3f} | {run['area_error']:.3f} |")


def print_settings(runs: list[dict]) -> None:
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(SEED_SUFFIX.sub("", run["name"]), []).append(run)

    def mean(group: list[dict], key: str) -> float:
        return statistics.fmean(run[key] for run in group)

    print("| Setting | Seeds | IoU, mean | SD | Lowest to highest | Precision | Recall | Thresholds | IoU at 0.5 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, group in sorted(groups.items(), key=lambda item: mean(item[1], "iou"), reverse=True):
        ious = [run["iou"] for run in group]
        spread = f"{statistics.stdev(ious):.3f}" if len(ious) > 1 else "n/a"
        thresholds = sorted({run["threshold"] for run in group if run["threshold"] is not None})
        chosen = ", ".join(f"{t:.2f}" for t in thresholds) or "n/a"
        print(f"| `{name}` | {len(group)} | {mean(group, 'iou'):.3f} | {spread} | {min(ious):.3f} to {max(ious):.3f} "
              f"| {mean(group, 'precision'):.3f} | {mean(group, 'recall'):.3f} | {chosen} | {mean(group, 'iou_half'):.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS, help="folder holding one folder per run")
    parser.add_argument("--seeds", action="store_true", help="average runs that differ only in their _s<seed> suffix")
    args = parser.parse_args()

    runs = read_runs(args.results.expanduser())
    if args.seeds:
        print_settings(runs)
    else:
        print_runs(runs)


if __name__ == "__main__":
    main()
