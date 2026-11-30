"""Train the XGBoost pixel classifier and score it on the validation chips.

    python scripts/train_xgboost.py                      # Sentinel-1 features
    python scripts/train_xgboost.py --optical            # + NDWI and MNDWI
    python scripts/train_xgboost.py --train-parquet DIR  # train on a Spark pixel table

Training rows are a per-class sample of the training chips' pixels (the same
fractions work with Spark's sampleBy). Validation keeps the true class mix: the
model is scored on every valid pixel of every validation chip, and the decision
threshold is the one with the best validation IoU.

The test chips and the Bolivia event are scored only with --final.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd

from floodmap.columns import LABEL_COLUMN, feature_names
from floodmap.data import HELD_OUT_SPLITS, ChipReader, data_root, split_chips
from floodmap.metrics import score_chips
from floodmap.models.xgboost_model import PARAMS, make_classifier
from floodmap.normalize import NormStats
from floodmap.tabular import class_fractions, load_pixel_table, predict_chips, sample_pixel_table

RESULTS = Path(__file__).resolve().parent.parent / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--optical", action="store_true", help="add the Sentinel-2 water indices")
    parser.add_argument("--train-parquet", type=Path, help="train on this Parquet pixel table instead of sampling chips")
    parser.add_argument("--rows", type=int, default=5_000_000, help="training rows to sample from the chips")
    parser.add_argument("--water-share", type=float, default=0.5, help="share of sampled training rows that are water")
    parser.add_argument("--early-stopping-rows", type=int, default=2_000_000, help="validation rows used to stop boosting")
    parser.add_argument("--max-depth", type=int, default=PARAMS["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=PARAMS["learning_rate"])
    parser.add_argument("--rounds", type=int, default=2000, help="upper limit on boosting rounds")
    parser.add_argument("--patience", type=int, default=50, help="early-stopping rounds")
    parser.add_argument("--device", default="cuda" if shutil.which("nvidia-smi") else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default: results/xgboost_<inputs>)")
    parser.add_argument("--final", action="store_true", help="also score the held-out test chips and Bolivia")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = list(feature_names(args.optical))
    out = args.out or RESULTS / ("xgboost_s1s2" if args.optical else "xgboost_s1")
    out.mkdir(parents=True, exist_ok=True)

    root = data_root()
    reader = ChipReader(root)
    stats = NormStats.load()
    train_chips, valid_chips = split_chips("train", root), split_chips("valid", root)

    started = time.time()
    if args.train_parquet:
        fractions = None
        train = load_pixel_table(args.train_parquet, args.optical)
    else:
        fractions = class_fractions(train_chips, reader, args.rows, args.water_share)
        train = sample_pixel_table(train_chips, reader, stats, fractions, args.optical, args.seed)
    # Early stopping watches a uniform sample of validation pixels, at the true class mix.
    valid_fraction = min(1.0, args.early_stopping_rows / (len(valid_chips) * 512 * 512))
    stop = sample_pixel_table(valid_chips, reader, stats, {0: valid_fraction, 1: valid_fraction}, args.optical, args.seed + 1)
    print(f"train rows {len(train):,} (water {train[LABEL_COLUMN].mean():.1%}), "
          f"early-stopping rows {len(stop):,} (water {stop[LABEL_COLUMN].mean():.1%}), "
          f"built in {time.time() - started:.0f}s", flush=True)

    overrides = {"max_depth": args.max_depth, "learning_rate": args.learning_rate}
    params = {**PARAMS, **overrides, "device": args.device, "seed": args.seed}
    model = make_classifier(args.rounds, args.device, args.seed, early_stopping_rounds=args.patience, **overrides)
    started = time.time()
    model.fit(train[names], train[LABEL_COLUMN], eval_set=[(stop[names], stop[LABEL_COLUMN])], verbose=50)
    train_seconds = time.time() - started
    booster = model.get_booster()[: model.best_iteration + 1]
    booster.set_param({"device": "cpu"})  # chips are scored from host memory
    booster.save_model(out / "model.json")
    print(f"trained {booster.num_boosted_rounds()} rounds in {train_seconds:.0f}s", flush=True)

    scores = score_chips(predict_chips(booster, valid_chips, reader, stats, args.optical), reader)
    threshold = scores.best_threshold()
    metrics = {
        "model": "xgboost",
        "inputs": "s1s2" if args.optical else "s1",
        "features": names,
        "train_rows": len(train),
        "train_source": str(args.train_parquet) if args.train_parquet else "chips",
        "sample_fractions": fractions,
        "params": params,
        "rounds": booster.num_boosted_rounds(),
        "train_seconds": round(train_seconds, 1),
        "valid": scores.summary(),
    }
    scores.chip_table(threshold).to_csv(out / "chips_valid.csv", index=False)

    if args.final:
        print("scoring held-out splits; do this once, for the final model only")
        for split in HELD_OUT_SPLITS:
            held_out = score_chips(predict_chips(booster, split_chips(split, root), reader, stats, args.optical), reader)
            metrics[split] = {"threshold": threshold, **held_out.pooled(threshold).as_dict(),
                              "per_event": {e: c.as_dict() for e, c in held_out.per_event(threshold).items()}}
            held_out.chip_table(threshold).to_csv(out / f"chips_{split}.csv", index=False)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    gain = booster.get_score(importance_type="gain")
    importance = pd.Series({name: gain.get(name, 0.0) for name in names}, name="gain").sort_values(ascending=False)
    importance.rename_axis("feature").to_csv(out / "feature_importance.csv")

    at_half, best = scores.pooled(0.5), scores.pooled(threshold)
    print(f"validation  IoU {at_half.iou:.4f} at 0.5  |  IoU {best.iou:.4f}, precision {best.precision:.4f}, "
          f"recall {best.recall:.4f} at {threshold:.2f}")
    for event, c in scores.per_event(threshold).items():
        print(f"  {event:10s} IoU {c.iou:.4f}  precision {c.precision:.4f}  recall {c.recall:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
