"""Train and score the XGBoost pixel classifier on Spark, from Parquet pixel tables.

    spark-submit scripts/train_xgboost_spark.py \
        --train /path/to/pixels/train --valid /path/to/pixels/valid \
        --train-rows 5000000 --water-share 0.5 --num-workers 8

Distributed counterpart of scripts/train_xgboost.py: same features, same
features and metrics. Training rows can be sampled per class or allocated
across hand and weak sources; validation rows keep their true class mix.
Scoring is a Spark aggregation to per-chip counts, so no pixel-level data
reaches the driver.

--leave-one-event-out runs the cross-validation used for model selection
instead: each fold scores hand-labeled training chips from one event while
excluding that event from both hand and weak training rows.

The saved model.json loads with plain xgboost, so the dashboard and
floodmap.tabular.predict_chips can use it without Spark. With --final, the
selected model scores test and Bolivia once using the validation threshold.
For a full-coverage Bolivia export, pass --bolivia-full with
--bolivia-predictions; the former must be ingested with
spark_ingest.py --splits bolivia --include-unlabeled.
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
from floodmap.data import HELD_OUT_EVENT
from floodmap.metrics import THRESHOLDS, ChipScores
from floodmap.models.xgboost_model import PARAMS, ROUNDS, make_spark_classifier
from floodmap.spark_sampling import source_class_fractions

RESULTS = Path(__file__).resolve().parent.parent / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="Parquet pixel table of the training chips")
    parser.add_argument("--valid", help="Parquet pixel table of the validation chips")
    parser.add_argument("--weak-train", help="optional Parquet weak-label training table")
    parser.add_argument("--optical", action="store_true", help="use the Sentinel-2 water indices too")
    parser.add_argument("--fractions", type=json.loads, help='per-class sampleBy fractions, e.g. \'{"0": 0.05, "1": 0.6}\'')
    parser.add_argument("--train-rows", type=int, help="sample this many training rows across source(s)")
    parser.add_argument("--water-share", type=float, default=0.5, help="water share within each sampled source")
    parser.add_argument("--weak-share", type=float, help="share of sampled training rows from weak data (requires --weak-train)")
    parser.add_argument("--leave-one-event-out", action="store_true", help="cross-validate over events instead")
    parser.add_argument("--num-workers", type=int, default=4, help="XGBoost workers (one Spark task each)")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="boosting rounds")
    parser.add_argument("--max-depth", type=int, default=PARAMS["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=PARAMS["learning_rate"])
    parser.add_argument("--min-child-weight", type=float, default=PARAMS["min_child_weight"])
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default: results/xgboost_<inputs>_spark)")
    parser.add_argument("--final", action="store_true", help="also score test and Bolivia after model selection")
    parser.add_argument("--test", help="Parquet test table (required with --final)")
    parser.add_argument("--bolivia", help="Parquet Bolivia table (required with --final)")
    parser.add_argument(
        "--bolivia-full",
        help="full radar-valid Bolivia table for prediction export (requires --bolivia-predictions)",
    )
    parser.add_argument("--bolivia-predictions", help="write Bolivia per-pixel probabilities to this Spark output path")
    args = parser.parse_args()
    if not args.leave_one_event_out and not args.valid:
        parser.error("--valid is required unless --leave-one-event-out is given")
    if args.train_rows is not None and args.train_rows < 1:
        parser.error("--train-rows must be positive")
    if not 0 < args.water_share < 1:
        parser.error("--water-share must be between 0 and 1")
    if args.weak_share is not None and not 0 <= args.weak_share <= 1:
        parser.error("--weak-share must be between 0 and 1")
    if args.weak_share is not None and not args.weak_train:
        parser.error("--weak-share requires --weak-train")
    if args.weak_train and args.fractions:
        parser.error("use --train-rows and --weak-share for controlled hand/weak sampling, not --fractions")
    if args.weak_train and args.train_rows is None:
        parser.error("--weak-train requires --train-rows for controlled source sampling")
    if args.weak_train and args.optical:
        parser.error("weak training tables contain radar features only; omit --optical")
    if args.train_rows is not None and args.fractions:
        parser.error("choose either --train-rows or --fractions")
    if args.final and (not args.test or not args.bolivia):
        parser.error("--final requires both --test and --bolivia")
    if args.bolivia_predictions and not args.final:
        parser.error("--bolivia-predictions requires --final")
    if args.bolivia_predictions and not args.bolivia_full:
        parser.error("--bolivia-predictions requires --bolivia-full for full-chip inference")
    if args.bolivia_full and not args.bolivia_predictions:
        parser.error("--bolivia-full requires --bolivia-predictions")
    if args.leave_one_event_out and args.final:
        parser.error("--final cannot be combined with --leave-one-event-out")
    return args


def read_pixels(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.parquet(path).where(F.col(LABEL_COLUMN) != -1)


def read_all_pixels(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.parquet(path)


def read_training_pixels(spark: SparkSession, path: str, optical: bool, source: str) -> DataFrame:
    columns = [*feature_names(optical), LABEL_COLUMN, "event"]
    return (
        read_pixels(spark, path)
        .where(F.col("event") != HELD_OUT_EVENT)
        .select(*columns)
        .withColumn("_source", F.lit(source))
    )


def sample(table: DataFrame, fractions: dict | None, seed: int) -> DataFrame:
    if not fractions:
        return table
    return table.sampleBy(LABEL_COLUMN, {int(k): float(v) for k, v in fractions.items()}, seed)


def sample_training_rows(
    table: DataFrame,
    fractions: dict | None,
    rows: int | None,
    water_share: float,
    weak_share: float,
    seed: int,
) -> DataFrame:
    """Sample legacy per-label fractions or a controlled source/class mixture."""
    if rows is None:
        if "_source" in table.columns:
            raise ValueError("source-aware training requires --train-rows")
        return sample(table, fractions, seed)
    if fractions:
        raise ValueError("do not combine --train-rows and --fractions")

    counts = {
        (row["_source"], int(row[LABEL_COLUMN])): int(row["count"])
        for row in table.groupBy("_source", LABEL_COLUMN).count().collect()
    }
    source_fractions = source_class_fractions(counts, rows, water_share, weak_share)
    grouped = table.withColumn(
        "_sampling_group",
        F.concat_ws("_", F.col("_source"), F.col(LABEL_COLUMN).cast("string")),
    )
    return (
        grouped.sampleBy("_sampling_group", source_fractions, seed)
        .drop("_sampling_group", "_source")
    )


def make_classifier(args: argparse.Namespace):
    return make_spark_classifier(
        args.optical,
        args.rounds,
        args.num_workers,
        args.device,
        args.seed,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        min_child_weight=args.min_child_weight,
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


def fixed_threshold_metrics(scores: ChipScores, threshold: float) -> dict:
    """Metrics at a preselected threshold without tuning on the scored split."""
    chips = scores.chip_table(threshold)
    area_error = (chips["pred_flood_frac"] - chips["true_flood_frac"]).abs()
    return {
        "threshold": threshold,
        "at_threshold": scores.pooled(threshold).as_dict(),
        "per_event": {event: counts.as_dict() for event, counts in scores.per_event(threshold).items()},
        "flood_area_mae": float(area_error.mean()),
    }


def write_probability_table(model, table: DataFrame, output: str, threshold: float) -> None:
    """Write pixel-level predictions needed to render the Bolivia dashboard."""
    probability = vector_to_array("probability")[1].cast("double")
    scored = (
        model.transform(table)
        .withColumn("p_water", probability)
        .withColumn("pred_water", (F.col("p_water") >= F.lit(threshold)).cast("byte"))
    )
    columns = ["chip_id", "event", "row", "col", LABEL_COLUMN, "p_water", "pred_water"]
    if PERMANENT_COLUMN in table.columns:
        columns.append(PERMANENT_COLUMN)
    (
        scored.select(*columns)
        .write.mode("error")
        .partitionBy("event")
        .parquet(output)
    )


def leave_one_event_out(args, train: DataFrame, hand: DataFrame) -> dict:
    """Fit on all but one training event and score that event's hand labels.

    train holds the training columns only. hand is the full hand-labeled table:
    scoring needs its chip ids and permanent-water flags, which train does not keep.
    """
    events = sorted(row["event"] for row in hand.select("event").distinct().collect())
    folds = {}
    for event in events:
        started = time.time()
        fold_train = train.where(F.col("event") != event)
        if args.train_rows is None:
            fit_rows = sample(fold_train.drop("_source"), args.fractions, args.seed)
        else:
            fit_rows = sample_training_rows(
                fold_train,
                args.fractions,
                args.train_rows,
                args.water_share,
                args.weak_share if args.weak_train else 0.0,
                args.seed,
            )
        model = make_classifier(args).fit(fit_rows)
        eval_rows = hand.where(F.col("event") == event)
        scores = score(model, eval_rows)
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
    if args.weak_train and args.weak_share is None:
        args.weak_share = 0.5
    names = list(feature_names(args.optical))
    inputs = "s1s2" if args.optical else "s1"
    mixture = f"_weak{round(args.weak_share * 100)}" if args.weak_train else ""
    out = args.out or RESULTS / f"xgboost_{inputs}{mixture}_spark"
    out.mkdir(parents=True, exist_ok=True)

    spark = SparkSession.builder.appName("floodmap-xgboost").getOrCreate()
    try:
        train = read_training_pixels(spark, args.train, args.optical, "hand")
        if args.weak_train:
            weak = read_training_pixels(spark, args.weak_train, args.optical, "weak")
            train = train.unionByName(weak)

        model_params = {
            "rounds": args.rounds,
            "max_depth": args.max_depth,
            "learning_rate": args.learning_rate,
            "min_child_weight": args.min_child_weight,
            "num_workers": args.num_workers,
            "device": args.device,
            "seed": args.seed,
        }
        metrics = {
            "model": "xgboost-spark",
            "inputs": inputs,
            "features": names,
            "train_path": args.train,
            "weak_train_path": args.weak_train,
            "held_out_event": HELD_OUT_EVENT,
            "weak_share": args.weak_share if args.weak_train else 0.0,
            "requested_train_rows": args.train_rows,
            "water_share": args.water_share,
            "sample_fractions": args.fractions,
            "params": model_params,
        }

        if args.leave_one_event_out:
            output = out / "leave_one_event_out.json"
            hand = read_pixels(spark, args.train).where(F.col("event") != HELD_OUT_EVENT)
            metrics["leave_one_event_out"] = result = leave_one_event_out(args, train, hand)
            print(f"leave-one-event-out mean IoU {result['mean_iou']:.4f} at {result['threshold']:.2f} "
                  f"({result['mean_iou_at_0.5']:.4f} at 0.5)")
        else:
            output = out / "metrics.json"
            training = train if args.train_rows is not None else train.drop("_source")
            started = time.time()
            fit_rows = sample_training_rows(
                training,
                args.fractions,
                args.train_rows,
                args.water_share,
                args.weak_share or 0.0,
                args.seed,
            )
            model = make_classifier(args).fit(fit_rows)
            metrics["train_seconds"] = round(time.time() - started, 1)
            model.get_booster().save_model(out / "model.json")

            valid_table = read_pixels(spark, args.valid)
            scores = score(model, valid_table)
            threshold = scores.best_threshold()
            metrics["valid"] = scores.summary()
            scores.chip_table(threshold).to_csv(out / "chips_valid.csv", index=False)
            at_half, best = scores.pooled(0.5), scores.pooled(threshold)
            print(f"validation  IoU {at_half.iou:.4f} at 0.5  |  IoU {best.iou:.4f}, "
                  f"precision {best.precision:.4f}, recall {best.recall:.4f} at {threshold:.2f}")

            if args.final:
                print("Scoring held-out test and Bolivia with the validation threshold.")
                for split, path in (("test", args.test), ("bolivia", args.bolivia)):
                    evaluation = read_pixels(spark, path)
                    final_scores = score(model, evaluation)
                    metrics[split] = fixed_threshold_metrics(final_scores, threshold)
                    final_scores.chip_table(threshold).to_csv(out / f"chips_{split}.csv", index=False)
                    print(f"{split}  IoU {final_scores.pooled(threshold).iou:.4f} "
                          f"precision {final_scores.pooled(threshold).precision:.4f} "
                          f"recall {final_scores.pooled(threshold).recall:.4f}")
                    if split == "bolivia" and args.bolivia_predictions:
                        full_bolivia = read_all_pixels(spark, args.bolivia_full)
                        write_probability_table(model, full_bolivia, args.bolivia_predictions, threshold)
                        metrics["bolivia_predictions"] = args.bolivia_predictions
                        print(f"wrote Bolivia per-pixel predictions to {args.bolivia_predictions}")

        output.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"wrote {output}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
