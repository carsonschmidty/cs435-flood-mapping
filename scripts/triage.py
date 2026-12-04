"""Write the triage list for a finished run.

    python scripts/triage.py --run results/unet_final

For every chips_<split>.csv in the run folder this writes triage_<split>.csv:
the chips ranked by predicted flooded share, with a review flag on the chips
whose predictions are least certain. triage.json records the entropy cut-off
behind the flag and how well the ranking matches the reference labels.

It reads only the saved per-chip tables, so it loads no model and scores
nothing again. A run made without --final has only the validation chips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from floodmap.triage import REVIEW_SHARE, TOP_K, triage_quality, triage_table


def write_triage(run: Path, review_share: float = REVIEW_SHARE, top_k: int = TOP_K) -> dict:
    """Write triage_<split>.csv for each chip table in the run folder; return the summary."""
    chip_tables = sorted(run.glob("chips_*.csv"))
    if not chip_tables:
        raise FileNotFoundError(f"no chips_<split>.csv in {run}")
    summary = {"review_share": review_share, "splits": {}}
    for path in chip_tables:
        split = path.stem.removeprefix("chips_")
        table, cutoff = triage_table(pd.read_csv(path), review_share)
        table.to_csv(run / f"triage_{split}.csv", index=False)
        summary["splits"][split] = {"review_entropy_cutoff": cutoff, **triage_quality(table, top_k)}
    (run / "triage.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder holding chips_<split>.csv")
    parser.add_argument("--review-share", type=float, default=REVIEW_SHARE, help="share of chips flagged for review")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="size of the most-flooded list that is checked")
    args = parser.parse_args()

    summary = write_triage(args.run, args.review_share, args.top_k)
    print("| Split | Chips | Rank correlation | Most flooded found | Flagged | Area error, flagged | Area error, others |")
    print("|---|---|---|---|---|---|---|")
    for split, q in summary["splits"].items():
        print(f"| {split} | {q['chips']} | {q['rank_correlation']:.3f} | {q['top_k_found']} of {q['top_k']} "
              f"| {q['review_chips']} | {q['area_error_review']:.3f} | {q['area_error_other']:.3f} |")
    print(f"wrote triage_<split>.csv and triage.json to {args.run}")


if __name__ == "__main__":
    main()
