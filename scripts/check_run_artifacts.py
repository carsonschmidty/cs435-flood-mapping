"""Check saved evaluation summaries and chip CSVs without loading models or rasters."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from floodmap.data import HELD_OUT_SPLITS, SPLIT_DIR, SPLIT_FILES, chip_event, data_root, split_chips
from floodmap.locations import check_splits
from floodmap.metrics import Confusion

COUNTS = ("tp", "fp", "fn", "tn")
PIXELS = ("valid_px", "true_water_px", "pred_water_px", "true_flood_px", "pred_flood_px")


def checked_confusion(metrics: dict, context: str) -> Confusion:
    counts = [metrics[key] for key in COUNTS]
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError(f"{context}: expected nonnegative integer confusion counts")
    confusion = Confusion(*counts)
    for key in ("iou", "precision", "recall"):
        reported, expected = metrics[key], getattr(confusion, key)
        if reported is None and math.isnan(expected):
            continue
        if not np.isclose(reported, expected, rtol=0, atol=1e-9, equal_nan=True):
            raise ValueError(f"{context}: {key} disagrees with confusion counts")
    return confusion


def check_split(chips: pd.DataFrame, expected: list[str], pooled: dict, events: dict, split: str) -> dict:
    if chips.empty or chips.chip_id.isna().any() or chips.chip_id.duplicated().any():
        raise ValueError(f"{split}: empty chip table or missing/duplicate chip IDs")
    actual = set(chips.chip_id)
    if unexpected := actual - set(expected):
        raise ValueError(f"{split}: unexpected chip IDs: {', '.join(sorted(unexpected))}")
    if chips.event.isna().any() or not chips.event.eq(chips.chip_id.map(chip_event)).all():
        raise ValueError(f"{split}: event does not match chip ID")
    values = chips[list(PIXELS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError(f"{split}: pixel counts must be nonnegative integers")
    if (values[:, 1:3] > values[:, :1]).any() or (values[:, 3:] > values[:, 1:3]).any():
        raise ValueError(f"{split}: flood/water counts exceed their denominators")

    totals = chips.groupby("event")[list(PIXELS)].sum()
    if set(totals.index) != set(events):
        raise ValueError(f"{split}: events differ between metrics and chip CSV")

    by_event = []
    for event, row in totals.iterrows():
        c = checked_confusion(events[event], f"{split}/{event}")
        if (c.tp + c.fp + c.fn + c.tn, c.tp + c.fn, c.tp + c.fp) != (
            row.valid_px, row.true_water_px, row.pred_water_px,
        ):
            raise ValueError(f"{split}/{event}: pixel totals disagree with chip CSV")
        by_event.append(c)

    c = checked_confusion(pooled, split)
    if any(getattr(c, key) != sum(getattr(event, key) for event in by_event) for key in COUNTS):
        raise ValueError(f"{split}: pooled confusion counts differ from event totals")

    # The shared scorer averages per-chip absolute flood-fraction error over
    # chips with at least one valid pixel. Derive it from counts for both trainers.
    supported = chips.loc[chips.valid_px > 0]
    area_error = (supported.pred_flood_px - supported.true_flood_px).abs() / supported.valid_px
    return {
        "chips": len(chips), "missing_chips": sorted(set(expected) - actual),
        "valid_pixels": int(chips.valid_px.sum()), "chips_with_valid_pixels": len(supported),
        "iou": c.iou, "precision": c.precision, "recall": c.recall,
        "flood_area_mae": float(area_error.mean()),
    }


def check_run(run: Path, root: Path, final: bool = False) -> dict:
    metrics = json.loads((run / "metrics.json").read_text())
    splits = {split: split_chips(split, root) for split in ("valid", *HELD_OUT_SPLITS) if final or split == "valid"}
    check_splits({"train": split_chips("train", root), **splits})
    valid = metrics["valid"]
    threshold = valid["best_threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("invalid validation threshold")

    result = {}
    for split, expected in splits.items():
        section = metrics[split]
        if split == "valid":
            pooled, events = valid["at_best_threshold"], valid["per_event_at_best_threshold"]
            reported_mae = valid.get("flood_area_mae_at_best_threshold")
        else:
            if section["threshold"] != threshold:
                raise ValueError(f"{split}: threshold differs from the validation threshold")
            pooled, events = section.get("at_threshold", section), section["per_event"]
            reported_mae = section.get("flood_area_mae")
        chips = pd.read_csv(run / f"chips_{split}.csv")
        result[split] = check_split(chips, expected, pooled, events, split)
        manifest = root / SPLIT_DIR / SPLIT_FILES[split]
        result[split]["split_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if reported_mae is not None and not np.isclose(
            reported_mae, result[split]["flood_area_mae"], rtol=0, atol=1e-9, equal_nan=True,
        ):
            raise ValueError(f"{split}: reported flood-area MAE differs from chip counts")
    return {"threshold": threshold, **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", type=Path, default=data_root(), help="dataset root containing the split manifests")
    parser.add_argument("--final", action="store_true", help="also check already-saved test and Bolivia artifacts")
    args = parser.parse_args()
    try:
        report = check_run(args.run, args.root, args.final)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Artifact check failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
