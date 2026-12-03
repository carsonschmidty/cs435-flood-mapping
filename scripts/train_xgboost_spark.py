"""Train and score the XGBoost pixel classifier on Spark, from Parquet pixel tables.

    spark-submit scripts/train_xgboost_spark.py \
        --train /path/to/pixels/train --valid /path/to/pixels/valid \
        --fractions '{"0": 0.05, "1": 0.6}' --num-workers 8

Distributed counterpart of scripts/train_xgboost.py: same features, same
hyperparameters, same metrics file. Training rows can be sampled per class
with sampleBy; validation rows keep their true class mix. Scoring is a Spark
aggregation to per-chip counts, so no pixel-level data reaches the driver.

--leave-one-event-out runs the cross-validation used for model selection
instead: each fold trains on all training events but one and is scored on the
event left out. Give it the unsampled training table and --fractions: the
fractions sample only the rows a fold trains on, and the held-out event is
scored in full, at its true class mix. Scoring a class-balanced table instead
overstates precision and IoU, because most of the dry pixels are missing.

The saved model.json loads with plain xgboost, so the dashboard and
floodmap.tabular.predict_chips can use it without Spark.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from floodmap.columns import LABEL_COLUMN, PERMANENT_COLUMN, feature_names
from floodmap.metrics import THRESHOLDS, ChipScores
from floodmap.models.xgboost_model import PARAMS, ROUNDS, make_spark_classifier

RESULTS = Path(__file__).resolve().parent.parent / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="Parquet pixel table of the training chips")
    parser.add_argument("--valid", help="Parquet pixel table of the validation chips")
    parser.add_argument("--optical", action="store_true", help="use the Sentinel-2 water indices too")
    parser.add_argument("--fractions", type=json.loads, help='per-class sampleBy fractions, e.g. \'{"0": 0.05, "1": 0.6}\'')
    parser.add_argument("--leave-one-event-out", action="store_true", help="cross-validate over events instead")
    parser.add_argument("--num-workers", type=int, default=4, help="XGBoost workers (one Spark task each)")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="boosting rounds")
    parser.add_argument("--max-depth", type=int, default=PARAMS["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=PARAMS["learning_rate"])
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default: results/xgboost_<inputs>_spark)")
    args = parser.parse_args()
    if not args.leave_one_event_out and not args.valid:
        parser.error("--valid is required unless --leave-one-event-out is given")
    return args


def read_pixels(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.parquet(path).where(F.col(LABEL_COLUMN) != -1)


def sample(table: DataFrame, fractions: dict | None, seed: int) -> DataFrame:
    if not fractions:
        return table
    return table.sampleBy(LABEL_COLUMN, {int(k): float(v) for k, v in fractions.items()}, seed)


def make_classifier(args: argparse.Namespace):
    return make_spark_classifier(
        args.optical,
        args.rounds,
        args.num_workers,
        args.device,
        args.seed,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
    )


def score(model, table: DataFrame) -> ChipScores:
    """Score a pixel table with one aggregation to per-chip, per-threshold counts."""
    prob = F.col("p_water")
    water = F.col(LABEL_COLUMN) == 1
    # Flood pixels are those outside permanent water; without the column, every pixel counts.
    flood = ~F.col(PERMANENT_COLUMN) if PERMANENT_COLUMN in table.columns else F.lit(True)
    clipped = F.least(F.greatest(prob, F.lit(1e-7)), F.lit(1 - 1e-7))
    entropy = -(clipped * F.log2(clipped) + (1 - clipped) * F.log2(1 - clipped))

    def count(condition):
        return F.sum(F.when(condition, 1).otherwise(0))

    aggregates = [
        F.count(F.lit(1)).alias("n"),
        count(water).alias("n_water"),
        count(water & flood).alias("n_flood"),
        F.sum(entropy).alias("entropy"),
    ]
    for k, threshold in enumerate(THRESHOLDS):
        hit = prob >= F.lit(float(threshold))
        aggregates += [
            count(hit & water).alias(f"tp_{k}"),
            count(hit & ~water).alias(f"fp_{k}"),
            count(hit & flood).alias(f"flood_{k}"),
        ]
    scored = model.transform(table).withColumn("p_water", vector_to_array("probability")[1].cast("double"))
    scores = ChipScores()
    indices = range(len(THRESHOLDS))
    for row in scored.groupBy("chip_id").agg(*aggregates).collect():
        scores.add_counts(
            row["chip_id"],
            n=row["n"],
            n_water=row["n_water"],
            n_flood=row["n_flood"],
            tp=[row[f"tp_{k}"] for k in indices],
            fp=[row[f"fp_{k}"] for k in indices],
            pred_flood=[row[f"flood_{k}"] for k in indices],
            entropy=row["entropy"],
        )
    return scores


def leave_one_event_out(args, train: DataFrame) -> dict:
    """One fold per training event: fit on the others, score on the one left out."""
    events = sorted(row["event"] for row in train.select("event").distinct().collect())
    folds = {}
    for event in events:
        started = time.time()
        fit_rows = sample(train.where(F.col("event") != event), args.fractions, args.seed)
        model = make_classifier(args).fit(fit_rows)
        scores = score(model, train.where(F.col("event") == event))
        folds[event] = {"scores": scores, "seconds": round(time.time() - started, 1)}
        print(f"  held out {event:10s} IoU {scores.pooled(0.5).iou:.4f} at 0.5 ({folds[event]['seconds']:.0f}s)", flush=True)

    # One threshold for all folds: the one with the best mean IoU across held-out events.
    def mean_iou(threshold: float) -> float:
        ious = [fold["scores"].pooled(threshold).iou for fold in folds.values()]
        ious = [iou for iou in ious if not math.isnan(iou)]
        return sum(ious) / len(ious)

    threshold = max((float(t) for t in THRESHOLDS), key=mean_iou)
    result = {"threshold": threshold, "mean_iou": mean_iou(threshold), "mean_iou_at_0.5": mean_iou(0.5), "folds": {}}
    for event, fold in folds.items():
        confusion = fold["scores"].pooled(threshold)
        water = confusion.tp + confusion.fn
        total = water + confusion.fp + confusion.tn
        result["folds"][event] = {**confusion.as_dict(), "water_fraction": water / total, "seconds": fold["seconds"]}
        print(f"  {event:10s} IoU {confusion.iou:.4f}  precision {confusion.precision:.4f}  recall {confusion.recall:.4f}  "
              f"water {water / total:.1%}")
    return result


def main() -> None:
    args = parse_args()
    names = list(feature_names(args.optical))
    inputs = "s1s2" if args.optical else "s1"
    out = args.out or RESULTS / f"xgboost_{inputs}_spark"
    out.mkdir(parents=True, exist_ok=True)

    spark = SparkSession.builder.appName("floodmap-xgboost").getOrCreate()
    train = read_pixels(spark, args.train)
    metrics = {"model": "xgboost-spark", "inputs": inputs, "features": names, "sample_fractions": args.fractions,
               "rounds": args.rounds, "max_depth": args.max_depth, "learning_rate": args.learning_rate,
               "num_workers": args.num_workers}

    if args.leave_one_event_out:
        output = out / "leave_one_event_out.json"
        metrics["leave_one_event_out"] = result = leave_one_event_out(args, train)
        print(f"leave-one-event-out mean IoU {result['mean_iou']:.4f} at {result['threshold']:.2f} "
              f"({result['mean_iou_at_0.5']:.4f} at 0.5)")
    else:
        output = out / "metrics.json"
        started = time.time()
        model = make_classifier(args).fit(sample(train, args.fractions, args.seed))
        metrics["train_seconds"] = round(time.time() - started, 1)
        model.get_booster().save_model(out / "model.json")

        scores = score(model, read_pixels(spark, args.valid))
        threshold = scores.best_threshold()
        metrics["valid"] = scores.summary()
        scores.chip_table(threshold).to_csv(out / "chips_valid.csv", index=False)
        at_half, best = scores.pooled(0.5), scores.pooled(threshold)
        print(f"validation  IoU {at_half.iou:.4f} at 0.5  |  IoU {best.iou:.4f}, precision {best.precision:.4f}, "
              f"recall {best.recall:.4f} at {threshold:.2f}")

    output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {output}")
    spark.stop()


if __name__ == "__main__":
    main()
