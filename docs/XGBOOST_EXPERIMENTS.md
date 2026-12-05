# Reproducing the Spark XGBoost experiments

This guide covers the S1-only distributed XGBoost baseline, validation tuning,
and fixed-budget weak-label sensitivity experiments run with Spark/YARN through
a CSU lab cluster node manager. The Parquet data is stored in HDFS, not in
this repository. See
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

## Prepare the Spark/YARN environment

Run from the project root, submitting through the node manager assigned to
your CSU lab cluster account. The Python environment used by the Spark driver
and executors must have XGBoost 2 or later, including its Spark integration,
available alongside the project's required packages:

```bash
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
metrics, and CSV outputs go to the `--out` directory on the submitting node.
The executor allocation shown above is an example; adjust it to the resources
available to your account.
Generated output directories are not guaranteed to be present in a fresh
checkout; preserve or transfer any runs you need, and use a new output
directory to avoid overwriting an earlier run.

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
seed-0 hand-only result comes from the tuning run; this command runs
hand-only seeds 1 and 2, then the four weak shares for all three seeds:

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

## 3. S2-index weak-label follow-up

The U-Net experiments also trained against the `S2IndexLabelWeak` masks. Run
the analogous XGBoost study with **S1-only features** and those S2-derived
labels as the weak training targets. This does not pass Sentinel-2 imagery or
NDWI/MNDWI features to XGBoost. The target mask's S2 origin may still carry
label noise, including any effects of cloud in the source imagery.

### Download and stage the S2-index labels

The weak S1 imagery, Otsu masks, and S2-index masks are separate GeoTIFF
directories under `WeaklyLabeled`, paired by chip ID. The S2-index masks are
labels derived from S2; they are not bands inside the S1 image. The separate
weak S2 imagery directory (`S2Weak`) is not needed for this experiment.

Check HDFS first:

```bash
RAW="hdfs:///user/$USER/data/sen1floods11/v1.1/data/flood_events/WeaklyLabeled"
hadoop fs -count "$RAW/S1Weak" "$RAW/S2IndexLabelWeak"
```

The recorded HDFS check found 4,384 files in each directory. Verify the
directories in your own HDFS account before relying on those inputs. If either
directory is missing, download the dataset's weak S1 chips and labels to a
staging directory with `--weak` (this does not download the separate
S2Weak imagery):

```bash
DATA_ROOT="$PWD/data/sen1floods11"
python scripts/download_data.py --root "$DATA_ROOT" --no-s2 --weak
```

If only `S2IndexLabelWeak` is missing while `S1Weak` is present, upload only
that label directory after confirming it does not already exist:

```bash
RAW="hdfs:///user/$USER/data/sen1floods11/v1.1/data/flood_events/WeaklyLabeled"
if hadoop fs -test -e "$RAW/S2IndexLabelWeak"; then
  echo "S2IndexLabelWeak already exists; do not upload over it"
else
  hadoop fs -put \
    "$DATA_ROOT/v1.1/data/flood_events/WeaklyLabeled/S2IndexLabelWeak" \
    "$RAW/"
  hadoop fs -count "$RAW/S2IndexLabelWeak"
fi
```

If `S1Weak` is absent, stage it too before running `spark_ingest.py`; the
S2-index labels need matching S1 chips.

### Build the weak S2-index table

This table uses weak S1 imagery and its S2-index label raster. It excludes
Bolivia and writes a separate `weak_s2index` directory:

```bash
PIXELS="hdfs:///user/$USER/data/floodmap/pixels"

spark-submit "${SPARK_ARGS[@]}" scripts/spark_ingest.py \
  --input-root "hdfs:///user/$USER/data/sen1floods11" \
  --out "$PIXELS" \
  --splits weak \
  --weak-labels s2index
```

In the XGBoost commands below, confirm that
`$PIXELS/weak_s2index/_SUCCESS` exists before training, then set:

```bash
WEAK_S2="$PIXELS/weak_s2index"
ROUNDS=400
```

The ingest writer refuses to overwrite an existing output by default. If
`weak_s2index` already exists, verify that it is complete and uses the
S2-index labels before reusing it.

### Replace hand rows with S2-index weak rows

This mirrors the U-Net replacement comparison: hold the total sample at 5M
rows and the target class balance at 50/50, varying the weak share. Keep
depth 8, learning rate 0.05, and 400 rounds fixed, as in the Otsu sensitivity
study. The existing hand-only three-seed runs are the 0% reference.

```bash
set -e
HAND="hdfs:///user/$USER/data/floodmap/pixels/hand"
WEAK_S2="hdfs:///user/$USER/data/floodmap/pixels/weak_s2index"
ROUNDS=400

for INPUT in "$HAND/train" "$HAND/valid" "$WEAK_S2"; do
  hadoop fs -test -e "$INPUT" || { echo "Missing required input: $INPUT" >&2; exit 1; }
done

for SPEC in 25:0.25 50:0.5 75:0.75 100:1.0; do
  TAG="${SPEC%%:*}"
  SHARE="${SPEC#*:}"
  for SEED in 0 1 2; do
    spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
      --train "$HAND/train" --weak-train "$WEAK_S2" --valid "$HAND/valid" \
      --train-rows 5000000 --water-share 0.5 --weak-share "$SHARE" \
      --max-depth 8 --learning-rate 0.05 --rounds "$ROUNDS" \
      --seed "$SEED" \
      --out "results/xgb_s2index_replace${TAG}_d8_lr0.05_r${ROUNDS}_s${SEED}"
  done
done
```

### Add weak rows while keeping the hand sample fixed

The U-Net also tested adding weak crops on top of all hand crops. The XGBoost
analogue below keeps a 5M hand-row sample and adds either 5M or 15M
S2-index weak rows, each sampled to a 50/50 water/non-water mix. This is a
10M- or 20M-row fit, respectively, so it intentionally does not hold total
training size fixed.

```bash
for SPEC in 100:10000000:0.5 300:20000000:0.75; do
  TAG="${SPEC%%:*}"
  REST="${SPEC#*:}"
  TOTAL="${REST%%:*}"
  SHARE="${REST#*:}"
  for SEED in 0 1 2; do
    spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
      --train "$HAND/train" --weak-train "$WEAK_S2" --valid "$HAND/valid" \
      --train-rows "$TOTAL" --water-share 0.5 --weak-share "$SHARE" \
      --max-depth 8 --learning-rate 0.05 --rounds "$ROUNDS" \
      --seed "$SEED" \
      --out "results/xgb_s2index_add${TAG}_d8_lr0.05_r${ROUNDS}_s${SEED}"
  done
done
```

For the additive runs, the 10M configuration uses `--weak-share 0.5`, and the
20M configuration uses `--weak-share 0.75`. Both therefore allocate 5M rows
to hand data; weak data contributes 5M and 15M rows, respectively. Compare
the 10M result with the 5M hand-only reference to estimate the effect of
adding an equal volume of weak examples. The 20M setting checks whether
tripling that weak volume adds further value.

Treat the replacement and additive runs as validation experiments. Do not pass
`--final` or score test or Bolivia while comparing configurations. The
selected model's final evaluation was run once after configuration selection;
see [RESULTS.md](./RESULTS.md). Sensitivity outputs (`metrics.json`, model
files, and `chips_valid.csv`) were written under the corresponding `results/`
run folders on the submitting node. These generated run folders are not
included in the repository.

### S2-index validation results

All runs use S1-only features, depth 8, learning rate 0.05, 400 rounds, and
three seeds (0, 1, 2). The tables report validation metrics; each run's IoU,
precision, and recall use that run's validation-selected threshold. Threshold
selection and scoring use the same split, so these validation scores may be
optimistic. `IoU at 0.5` uses a fixed threshold. The hand-only rows are the
same three-seed baseline in both tables.

#### Replacing hand rows

Each configuration requests 5M total training rows, with the indicated share
from S2-index weak labels and the rest from hand labels.

| Setting | Runs | IoU, mean | SD | Lowest to highest | Precision | Recall | IoU at 0.5 | Selected thresholds (seeds 0, 1, 2) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Hand only | 3 | 0.606481 | 0.000134 | 0.606339 to 0.606606 | 0.789711 | 0.723291 | 0.487434 | 0.80, 0.80, 0.80 |
| 25% S2-index | 3 | 0.606776 | 0.000043 | 0.606746 to 0.606826 | 0.802065 | 0.713638 | 0.503600 | 0.80, 0.80, 0.80 |
| 50% S2-index | 3 | 0.605195 | 0.000234 | 0.605025 to 0.605461 | 0.814291 | 0.702100 | 0.517486 | 0.80, 0.80, 0.80 |
| 75% S2-index | 3 | 0.603301 | 0.000065 | 0.603249 to 0.603374 | 0.787694 | 0.720452 | 0.529756 | 0.75, 0.75, 0.75 |
| 100% S2-index | 3 | 0.597882 | 0.000366 | 0.597567 to 0.598283 | 0.799558 | 0.703295 | 0.541283 | 0.75, 0.75, 0.75 |

#### Adding weak rows to the full hand sample

The hand sample remains 5M rows. The added weak rows bring the requested total
to 10M or 20M.

| Setting | Runs | IoU, mean | SD | Lowest to highest | Precision | Recall | IoU at 0.5 | Selected thresholds (seeds 0, 1, 2) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Hand only | 3 | 0.606481 | 0.000134 | 0.606339 to 0.606606 | 0.789711 | 0.723291 | 0.487434 | 0.80, 0.80, 0.80 |
| Hand + 5M S2-index weak rows (10M total) | 3 | 0.605544 | 0.000226 | 0.605292 to 0.605726 | 0.814703 | 0.702263 | 0.517642 | 0.80, 0.80, 0.80 |
| Hand + 15M S2-index weak rows (20M total) | 3 | 0.603921 | 0.000303 | 0.603671 to 0.604258 | 0.787677 | 0.721351 | 0.530063 | 0.75, 0.75, 0.75 |

#### By validation event

Mean event IoU across seeds, with each run evaluated at its own
validation-selected threshold:

| Event | Hand only | 25% replace | 50% replace | 75% replace | 100% replace | Hand + 5M weak | Hand + 15M weak |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ghana | 0.428 | 0.425 | 0.419 | 0.463 | 0.458 | 0.419 | 0.464 |
| India | 0.659 | 0.658 | 0.657 | 0.660 | 0.657 | 0.657 | 0.660 |
| Mekong | 0.855 | 0.858 | 0.860 | 0.862 | 0.862 | 0.860 | 0.862 |
| Nigeria | 0.728 | 0.724 | 0.718 | 0.733 | 0.726 | 0.718 | 0.733 |
| Pakistan | 0.432 | 0.441 | 0.449 | 0.429 | 0.442 | 0.449 | 0.429 |
| Paraguay | 0.549 | 0.539 | 0.524 | 0.527 | 0.496 | 0.525 | 0.529 |
| Somalia | 0.138 | 0.140 | 0.141 | 0.136 | 0.137 | 0.141 | 0.136 |
| Spain | 0.730 | 0.734 | 0.738 | 0.728 | 0.730 | 0.738 | 0.728 |
| Sri-Lanka | 0.672 | 0.676 | 0.675 | 0.669 | 0.641 | 0.676 | 0.669 |
| USA | 0.577 | 0.588 | 0.599 | 0.563 | 0.574 | 0.599 | 0.563 |

At the validation-selected threshold, 25% S2-index replacement is essentially
unchanged from hand-only (0.606776 vs. 0.606481). Higher replacement shares
trend lower, reaching 0.597882 with weak labels only. The additive runs also
do not improve on hand-only validation IoU (0.605544 and 0.603921). IoU at the
fixed 0.5 threshold rises with weak share, while the 75% and 100% replacement
runs and the 15M-additive runs select 0.75 rather than 0.80. Compare the
validation-selected scores when judging each run's best validation operating
point.

These are validation comparisons, not held-out test results. Test and Bolivia
were not scored during the sensitivity runs. The 25% S2-index replacement had
the highest mean validation IoU (0.606776 versus 0.606481 for hand-only), but
the margin was small. The selected seed-0 model was subsequently refit and
evaluated once on test and Bolivia; see [RESULTS.md](./RESULTS.md) for those
scores and the saved run artifacts.

## Recorded training throughput

The saved `metrics.json` files record `requested_train_rows` and
`train_seconds`. The table below estimates nominal training throughput as
requested rows divided by `train_seconds`, in thousands of rows per second
(krows/s). Seed values appear in seed order 0, 1, 2. Spark's stratified
sampling is probabilistic, so the actual sampled row count may differ slightly
from the requested count; exact realized-row throughput cannot be recovered
from these metrics.

`train_seconds` measures sample selection and model fitting. It excludes
validation scoring and is not the full Spark application wall time. These
figures are useful as recorded per-run timings, not as a controlled comparison
of cluster throughput across configurations with different row counts, tree
depths, or boosting rounds.

### Hand-only tuning runs

| Configuration | `train_seconds` | Throughput |
|---|---:|---:|
| Depth 4, learning rate 0.05, 400 rounds | 50.1 s | 99.80 krows/s |
| Depth 4, learning rate 0.10, 400 rounds | 46.3 s | 107.99 krows/s |
| Depth 6, learning rate 0.05, 400 rounds | 59.1 s | 84.60 krows/s |
| Depth 6, learning rate 0.10, 400 rounds (baseline) | 58.7 s | 85.18 krows/s |
| Depth 8, learning rate 0.05, 400 rounds (seed 0 tuning run) | 119.0 s | 42.02 krows/s |
| Depth 8, learning rate 0.10, 400 rounds | 82.7 s | 60.46 krows/s |
| Depth 8, learning rate 0.05, 200 rounds | 56.4 s | 88.65 krows/s |
| Depth 8, learning rate 0.05, 400 rounds (seed 1) | 89.0 s | 56.18 krows/s |
| Depth 8, learning rate 0.05, 400 rounds (seed 2) | 88.3 s | 56.63 krows/s |
| Depth 8, learning rate 0.05, 800 rounds | 149.9 s | 33.36 krows/s |

Each run requested 5M rows. The seed-0 400-round tuning run is listed
separately because it is the existing tuning artifact; it was not rerun as
part of the three-seed weak-label comparison.

### Weak-label replacement and additive runs

| Training mixture | Throughput by seed (krows/s) | Mean (krows/s) |
|---|---|---:|
| Otsu replacement, 25% | 44.88, 42.59, 42.52 | 43.33 |
| Otsu replacement, 50% | 42.55, 42.81, 42.77 | 42.71 |
| Otsu replacement, 75% | 43.59, 42.99, 43.86 | 43.48 |
| Otsu replacement, 100% | 10.57, 46.73, 46.43 | 34.58 |
| S2-index replacement, 25% | 44.33, 45.29, 44.33 | 44.65 |
| S2-index replacement, 50% | 42.55, 42.44, 44.72 | 43.24 |
| S2-index replacement, 75% | 42.74, 42.37, 41.98 | 42.36 |
| S2-index replacement, 100% | 42.59, 42.48, 42.81 | 42.63 |
| S2-index additive, 10M total rows | 63.37, 63.49, 64.02 | 63.63 |
| S2-index additive, 20M total rows | 84.89, 83.19, 84.18 | 84.09 |

Replacement runs requested 5M rows each; additive runs requested 10M or 20M
rows. The Otsu 100% seed-0 run took 473.0 seconds (10.57 krows/s), while seeds
1 and 2 were 107.0 and 107.7 seconds (46.73 and 46.43 krows/s); its mean is
therefore strongly affected by that run.

### Final and smoke runs

| Run | Requested rows | `train_seconds` | Throughput |
|---|---:|---:|---:|
| Hand-only final (`xgb_final_bolivia_s0`) | 5M | 90.0 s | 55.56 krows/s |
| Selected final, 25% S2-index weak (`xgb_final_s2index_replace25_s0`) | 5M | 110.9 s | 45.09 krows/s |
| Smoke test (`xgb_smoke`) | 100K | 15.2 s | 6.58 krows/s |

The run folders and their `metrics.json` files are generated outputs and are
not included in a fresh checkout. The leave-one-event-out run records fold
times in its separate evaluation artifact, not in these `metrics.json`
throughput figures.
