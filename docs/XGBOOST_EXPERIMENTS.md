# Reproducing the Spark XGBoost experiments

This guide covers the S1-only distributed XGBoost baseline, validation tuning,
and fixed-budget weak-label sensitivity experiment run on CSU Frankfort. The
Parquet data is stored in HDFS, not in this repository. See
[REPRODUCING_PARQUET.md](./REPRODUCING_PARQUET.md) for how those tables were
generated.

## Data and experiment setup

The commands below assume these HDFS outputs:

```text
hdfs:///user/$USER/data/floodmap/pixels/hand/{train,valid,test,bolivia}
hdfs:///user/$USER/data/floodmap/pixels/weak_otsu
```

Hand-labeled Bolivia pixels are excluded from training. Validation uses the
hand-labeled `valid` split. The weak Otsu data is used for training only; its
labels are not used for validation or final evaluation.

The experiments use a fixed training budget of 5,000,000 sampled pixels and a
target 50/50 water/non-water mix. For mixed-source runs, `--weak-share` is the
target fraction of sampled training rows from the weak table; the remainder
comes from hand-labeled training data. Spark's stratified `sampleBy` is
probabilistic, so the realized row count and proportions may differ slightly
from their targets.

## Prepare the Frankfort environment

Run from the project directory. The Python environment used by the Spark
driver and executors must have XGBoost 2 or later, including its Spark
integration, available alongside the project's required packages:

```bash
cd ~/code/cs435/final_project/cs435-flood-mapping
set -e

SPARK_PYTHON="$HOME/venvs/floodmap-ingest/bin/python"
export PYSPARK_DRIVER_PYTHON="$SPARK_PYTHON"
export PYSPARK_PYTHON="$SPARK_PYTHON"

"$SPARK_PYTHON" -c 'import xgboost; print("XGBoost", xgboost.__version__)'
zip -r floodmap.zip floodmap

HAND="hdfs:///user/$USER/data/floodmap/pixels/hand"
WEAK="hdfs:///user/$USER/data/floodmap/pixels/weak_otsu"

SPARK_ARGS=(
  --master yarn --deploy-mode client
  --num-executors 4 --executor-cores 4 --executor-memory 4G
  --conf spark.executor.memoryOverhead=1G
  --conf "spark.pyspark.python=$SPARK_PYTHON"
  --py-files floodmap.zip
)
```

The venv path must be usable by YARN executors as well as the driver. Model,
metrics, and CSV outputs go to the `--out` directory on the Frankfort driver.
Use a new output directory if you want to preserve an earlier run.

## 1. Hand-only baseline and parameter tuning

First run the hand-only reference model (depth 6, learning rate 0.1, 400
rounds):

```bash
spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
  --train "$HAND/train" --valid "$HAND/valid" \
  --train-rows 5000000 --water-share 0.5 \
  --max-depth 6 --learning-rate 0.1 --rounds 400 \
  --seed 0 --out results/xgb_hand_s0
```

The validation parameter search compared depths 4, 6, and 8 with learning
rates 0.05 and 0.1, using 400 rounds. The baseline above is the depth-6,
learning-rate-0.1 combination; run the other five combinations with:

```bash
for DEPTH in 4 6 8; do
  for LR in 0.05 0.1; do
    if [[ "$DEPTH" == "6" && "$LR" == "0.1" ]]; then
      continue
    fi
    spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
      --train "$HAND/train" --valid "$HAND/valid" \
      --train-rows 5000000 --water-share 0.5 \
      --max-depth "$DEPTH" --learning-rate "$LR" --rounds 400 \
      --seed 0 --out "results/xgb_hand_depth${DEPTH}_lr${LR}_s0"
  done
done
```

Depth 8 / learning rate 0.05 had the highest one-seed validation IoU, so the
round-count comparison held that pair fixed:

```bash
for ROUNDS in 200 800; do
  spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
    --train "$HAND/train" --valid "$HAND/valid" \
    --train-rows 5000000 --water-share 0.5 \
    --max-depth 8 --learning-rate 0.05 --rounds "$ROUNDS" \
    --seed 0 --out "results/xgb_hand_d8_lr0.05_r${ROUNDS}_s0"
done
```

The 400-round result is the tuning run at
`results/xgb_hand_depth8_lr0.05_s0`; it is not necessary to rerun it for the
round-count comparison.

### Hand-only validation results

IoU is reported at the threshold selected by that run's validation set. The
first two tuning tables use seed 0.

| Depth | Learning rate | Rounds | Validation threshold | Validation IoU |
|---:|---:|---:|---:|---:|
| 4 | 0.05 | 400 | 0.80 | 0.605337 |
| 4 | 0.10 | 400 | 0.80 | 0.605749 |
| 6 | 0.05 | 400 | 0.80 | 0.606158 |
| 6 | 0.10 | 400 | 0.80 | 0.606029 |
| 8 | 0.05 | 400 | 0.80 | **0.606339** |
| 8 | 0.10 | 400 | 0.80 | 0.605876 |

| Depth | Learning rate | Rounds | Seed | Validation threshold | Validation IoU |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.05 | 200 | 0 | 0.80 | 0.606281 |
| 8 | 0.05 | 400 | 0 | 0.80 | **0.606339** |
| 8 | 0.05 | 800 | 0 | 0.80 | 0.606299 |

These settings performed very similarly; the small differences do not
establish that one setting is meaningfully better. Depth 8, learning rate
0.05, and 400 rounds were fixed for the weak-data experiment for consistency.

## 2. Weak-label sensitivity experiment

The planned sensitivity comparison uses three seeds for each training mixture:
0% weak data (hand-only), then 25%, 50%, 75%, and 100% weak Otsu data. The
hand-only seed-0 result is already available from the tuning run; this command
runs hand-only seeds 1 and 2, then the four weak shares for all three seeds:

```bash
ROUNDS=400

# Complete the hand-only three-seed baseline; seed 0 is the tuning run above.
for SEED in 1 2; do
  spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
    --train "$HAND/train" --valid "$HAND/valid" \
    --train-rows 5000000 --water-share 0.5 \
    --max-depth 8 --learning-rate 0.05 --rounds "$ROUNDS" \
    --seed "$SEED" \
    --out "results/xgb_hand_d8_lr0.05_r${ROUNDS}_s${SEED}"
done

# Compare weak-data shares, three seeds per share.
for SPEC in 25:0.25 50:0.5 75:0.75 100:1.0; do
  TAG="${SPEC%%:*}"
  SHARE="${SPEC#*:}"
  for SEED in 0 1 2; do
    spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
      --train "$HAND/train" --weak-train "$WEAK" --valid "$HAND/valid" \
      --train-rows 5000000 --water-share 0.5 --weak-share "$SHARE" \
      --max-depth 8 --learning-rate 0.05 --rounds "$ROUNDS" \
      --seed "$SEED" \
      --out "results/xgb_weak${TAG}_d8_lr0.05_r${ROUNDS}_s${SEED}"
  done
done
```

### Sensitivity results

Values below are validation IoUs at each run's own validation-selected
threshold. The standard deviation is the sample standard deviation across
three seeds.

| Weak share | Per-seed IoU (seeds 0, 1, 2) | Mean IoU | Std. dev. | Mean precision | Mean recall | Selected thresholds (seeds 0, 1, 2) |
|---:|---|---:|---:|---:|---:|---|
| 0% (hand-only) | 0.606339, 0.606606, 0.606499 | **0.606481** | 0.000134 | 0.789711 | 0.723291 | 0.80, 0.80, 0.80 |
| 25% | 0.598853, 0.599565, 0.599487 | 0.599302 | 0.000390 | 0.774908 | 0.725620 | 0.80, 0.80, 0.80 |
| 50% | 0.576377, 0.575977, 0.576941 | 0.576432 | 0.000484 | 0.776875 | 0.690797 | 0.85, 0.85, 0.85 |
| 75% | 0.555593, 0.554979, 0.555231 | 0.555267 | 0.000309 | 0.788988 | 0.653384 | 0.95, 0.90, 0.90 |
| 100% | 0.539763, 0.539506, 0.539126 | 0.539465 | 0.000321 | 0.766257 | 0.645726 | 0.95, 0.95, 0.95 |

Mean IoU by validation event across the three seeds:

| Validation event | 0% weak | 25% weak | 50% weak | 75% weak | 100% weak |
|---|---:|---:|---:|---:|---:|
| Ghana | 0.428 | 0.441 | 0.406 | 0.366 | 0.365 |
| India | 0.659 | 0.660 | 0.641 | 0.624 | 0.618 |
| Mekong | 0.855 | 0.851 | 0.837 | 0.827 | 0.824 |
| Nigeria | 0.728 | 0.715 | 0.670 | 0.628 | 0.614 |
| Pakistan | 0.432 | 0.397 | 0.380 | 0.382 | 0.363 |
| Paraguay | 0.549 | 0.554 | 0.537 | 0.497 | 0.483 |
| Somalia | 0.138 | 0.129 | 0.117 | 0.112 | 0.103 |
| Spain | 0.730 | 0.731 | 0.719 | 0.704 | 0.687 |
| Sri-Lanka | 0.672 | 0.674 | 0.669 | 0.668 | 0.647 |
| USA | 0.577 | 0.601 | 0.614 | 0.601 | 0.580 |

Per-event values are means across seeds, with each seed's own validation-
selected threshold. The individual run `metrics.json` files contain the
unaggregated per-event precision, recall, and confusion counts.

Under this fixed 5-million-row budget and with Otsu weak labels, validation
performance declined as the weak-data share increased. At fixed budget, weak
rows replace hand-labeled training rows; this experiment does not test adding
weak data on top of the full hand-labeled sample. The current result therefore
answers the fixed-budget question, not whether a larger total dataset with
additional weak rows could help.

Test and Bolivia were not used for this tuning or sensitivity analysis. They
remain reserved for one evaluation after selecting the final model. The
experiment outputs (`metrics.json`, model files, and `chips_valid.csv`) are
stored in the corresponding `results/` run folders on the Frankfort driver.
