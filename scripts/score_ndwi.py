"""Score an NDWI threshold baseline against the hand labels.

    python scripts/score_ndwi.py

NDWI is (green - near infrared) / (green + near infrared), from Sentinel-2 bands
B3 and B8. Open water reflects green light and absorbs near infrared, so its
NDWI is high. The baseline calls a pixel water when its NDWI is at or above one
cutoff. Nothing is trained.

Validation is reported at three cutoffs: the one with the best pooled IoU on the
training split, the conventional cutoff of 0, and the best cutoff on validation
itself, which is how the thresholds of the trained models are chosen. Pixels are
scored under the shared valid-pixel rule. Where both bands are zero NDWI is
undefined and the pixel counts as dry. No cloud mask is applied. Only the
training and validation splits are read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from floodmap.data import S2_BANDS, ChipReader, data_root, split_chips, valid_mask
from floodmap.features import normalized_difference
from floodmap.locations import check_splits
from floodmap.metrics import ChipScores

OUT = Path(__file__).resolve().parent.parent / "results" / "ndwi_baseline"
GREEN, NIR = S2_BANDS.index("B3"), S2_BANDS.index("B8")
CUTOFFS = np.linspace(-0.5, 0.5, 101).round(2) + 0.0  # adding 0.0 turns -0.0 into 0.0
STANDARD_CUTOFF = 0.0
UNDEFINED = -1.0  # below every cutoff, so a pixel without NDWI is never called water


def score_split(chips: list[str], reader: ChipReader) -> tuple[ChipScores, int]:
    """Count the valid pixels of every chip at every cutoff. Also return how many had no NDWI."""
    # ChipScores only needs a score that rises with water and a sorted list of cutoffs.
    scores = ChipScores(thresholds=CUTOFFS.copy())
    undefined = 0
    for chip in chips:
        label = reader.label(chip)
        valid = valid_mask(label, reader.s1(chip))
        s2 = reader.s2(chip)
        ndwi = normalized_difference(s2[GREEN], s2[NIR])[valid]
        missing = np.isnan(ndwi)
        undefined += int(missing.sum())
        scores.add(chip, np.where(missing, UNDEFINED, ndwi), label[valid], reader.permanent_water(chip)[valid])
    return scores, undefined


def at_cutoff(scores: ChipScores, cutoff: float) -> dict:
    table = scores.chip_table(cutoff)
    area_error = (table["pred_flood_frac"] - table["true_flood_frac"]).abs()
    return {"cutoff": cutoff, **scores.pooled(cutoff).as_dict(), "flood_area_mae": float(area_error.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_root())
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    splits = {split: split_chips(split, args.root) for split in ("train", "valid")}
    check_splits(splits)
    if any(not chips for chips in splits.values()):
        parser.error("split manifests must contain chips")

    reader = ChipReader(args.root)
    scored = {split: score_split(chips, reader) for split, chips in splits.items()}
    train_cutoff = scored["train"][0].best_threshold()
    valid_cutoff = scored["valid"][0].best_threshold()

    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": "ndwi-threshold",
        "inputs": "s2",
        "rule": "water where NDWI >= cutoff",
        "cutoffs": {"train_selected": train_cutoff, "standard": STANDARD_CUTOFF, "valid_best": valid_cutoff},
    }
    event_rows = []
    for split, (scores, undefined) in scored.items():
        chip_table = scores.chip_table(train_cutoff).drop(columns="mean_entropy")  # NDWI is not a probability
        chip_table.to_csv(args.out / f"chips_{split}.csv", index=False)
        valid_pixels = int(chip_table["valid_px"].sum())
        metrics[split] = {
            "chips": len(chip_table),
            "valid_pixels": valid_pixels,
            "water_fraction": float(chip_table["true_water_px"].sum() / valid_pixels) if valid_pixels else float("nan"),
            "undefined_pixels": undefined,
            "at_train_cutoff": at_cutoff(scores, train_cutoff),
            "at_standard_cutoff": at_cutoff(scores, STANDARD_CUTOFF),
            "at_valid_best_cutoff": at_cutoff(scores, valid_cutoff),
            "cutoff_sweep": {f"{c:.2f}": scores.pooled(float(c)).iou for c in CUTOFFS},
        }
        chip_counts = chip_table.groupby("event").size()
        for event, c in scores.per_event(train_cutoff).items():
            event_rows.append({
                "split": split, "event": event, "chips": chip_counts[event],
                "valid_pixels": c.tp + c.fp + c.fn + c.tn,
                "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn,
                "iou": c.iou, "precision": c.precision, "recall": c.recall,
            })
        for name, cutoff in (("train cutoff", train_cutoff), ("cutoff 0", STANDARD_CUTOFF), ("best on valid", valid_cutoff)):
            c = scores.pooled(cutoff)
            print(f"{split}  {name:13s} {cutoff:+.2f}  IoU {c.iou:.4f}, precision {c.precision:.4f}, recall {c.recall:.4f}")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    pd.DataFrame(event_rows).to_csv(args.out / "ndwi_by_event.csv", index=False, float_format="%.8f")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
