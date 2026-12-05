# Flood mapping on Sen1Floods11

CS435 term project: Large-Scale Flood Mapping Using Satellite Imagery and
Machine Learning. The goal is a per-pixel water map for each Sentinel-1 chip of
the [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) dataset, and
from it a ranked list of the chips with the most flooding.

This repository holds the project code and reproduction instructions. The
documented workflow generates hand-labeled and weak-label Spark Parquet tables
in HDFS; generated tables are not bundled here. The Bolivia dashboard entry
point is `scripts/visualization/app.py` and requires staged input rasters and
prediction tables. `scripts/triage.py` writes the ranked triage list from a run's
saved per-chip tables.

- [docs/ROADMAP.md](docs/ROADMAP.md): the proposal as numbered steps, with what
  is done and what is left.
- [docs/REPRODUCING_PARQUET.md](docs/REPRODUCING_PARQUET.md): how to stage the
  dataset in HDFS and recreate the hand-labeled and weak-label Parquet tables.
- [docs/VISUALIZATION.md](docs/VISUALIZATION.md): stage Bolivia's S1 imagery,
  labels, Otsu baseline and permanent-water masks, generate predictions, and
  run the dashboard.
- [docs/PRESENTER_HANDBOOK.md](docs/PRESENTER_HANDBOOK.md): architecture,
  decisions and a Q&A bank for presenting the project without reading the code.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -e ".[dev]"                             # add ",spark" for the Spark classifier
pytest
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Data

```bash
python scripts/download_data.py            # hand-labeled chips, about 1.9 GB
python scripts/download_data.py --weak     # + weakly labeled Sentinel-1 chips and labels, about 7.4 GB
python scripts/download_data.py --no-s2 --weak  # hand + weak data without hand-labeled optical rasters
```

The files go to `~/data/sen1floods11`; set `SEN1FLOODS11_ROOT` to put them
elsewhere. The folder mirrors the public bucket, so a copy made with
`gsutil rsync` works too. `floodmap/data.py` reads it: `split_chips("train")`
lists the chips of a split and `ChipReader` returns the rasters of a chip.

| Split | Chips | Used for |
|---|---|---|
| `train` | 252 | fitting models |
| `valid` | 89 | choosing between models and setting thresholds |
| `test` | 90 | the final score, once |
| `bolivia` | 15 | the final score on a flood no model has seen, once |
| weakly labeled | 4,384 (4,160 outside Bolivia) | extra training data with automatic labels |

| Raster | Contents |
|---|---|
| Sentinel-1 | 2 bands, VV and VH backscatter in dB; NaN where the radar has no data |
| Sentinel-2 | 13 bands, B1 to B12 with B8A after B8; hand-labeled chips only by default |
| Label | 1 water, 0 not water, -1 no data |
| JRC permanent water | 1 where water is normally present; hand-labeled chips only |

Three rules apply to every model, so that their scores can be compared:

- **Valid pixels.** A pixel is used for training and scoring only if it has a
  label (not -1) and both radar bands are present. The rule is
  `floodmap.data.valid_mask`.
- **Held-out data.** The test chips and the Bolivia event are not looked at
  while models are being developed. The weakly labeled Bolivia chips are never
  trained on; `weak_chips()` leaves them out.
- **Normalization.** Each band is clipped to its 0.1 to 99.9 percentile range
  and then standardized, with statistics taken from the training split only.
  They are stored in `artifacts/norm_stats.json`, which
  `scripts/compute_stats.py` rebuilds.

## Pixel table

The tabular models read a table with one row per valid pixel, which the
preprocessing job writes as Parquet. This table is the hand-off between the
two halves of the project, so its column names are defined once, in
`floodmap/columns.py`, and `floodmap/features.py` is the reference definition
of every feature. Readers ignore any other columns.

| Column | Type | Meaning |
|---|---|---|
| `chip_id` | string | e.g. `Ghana_103272` |
| `event` | string | flood event, the part of `chip_id` before the first underscore |
| `row`, `col` | int | pixel position in the 512 x 512 chip |
| `vv`, `vh` | float | backscatter in dB, clipped to the training-split 0.1 to 99.9 percentile range |
| `vv_minus_vh` | float | `vv - vh` |
| `{vv,vh}_{mean,std}{3,7}` | float | mean and standard deviation over a 3 x 3 or 7 x 7 window, 8 columns |
| `ndwi`, `mndwi` | float | `(B3 - B8) / (B3 + B8)` and `(B3 - B11) / (B3 + B11)`; optional, needs Sentinel-2 |
| `cloud` | bool | Optical tables only. Flagged rows retain their radar features and have missing `ndwi` and `mndwi`. |
| `label` | int | 0 not water, 1 water |
| `perm_water` | bool | JRC permanent water; hand-labeled chips only |

A window uses only the pixels that exist: at a chip edge or next to missing
radar it shrinks instead of being padded. It never crosses into another chip,
so the features of a chip can be computed in one task, with no shuffle.

```python
from floodmap.columns import feature_names
from floodmap.features import pixel_features

features = pixel_features(s1, stats)            # (11, 512, 512), ordered as feature_names()
features = pixel_features(s1, stats, s2)        # (13, 512, 512), with ndwi and mndwi
```

`s1` and `s2` come from `ChipReader` and `stats` from `NormStats.load()`.

## Models

Every model answers the same question for every pixel of a chip: what is the
probability that this pixel is water? A chip is 512 x 512 pixels at 10 m.

### XGBoost pixel classifier

`floodmap/models/xgboost_model.py`

Gradient-boosted decision trees over a table with one row per pixel. A tree
model has no notion of neighbouring pixels, so the surroundings of a pixel are
given to it as features: the mean and standard deviation of the backscatter in
a small window around it.

It reads the feature columns of the [pixel table](#pixel-table): 11 from the
radar, or 13 with the two optical indices.

```python
from floodmap.columns import feature_names
from floodmap.models.xgboost_model import make_classifier, make_spark_classifier

model = make_classifier()                       # single machine
model.fit(table[list(feature_names())], table["label"])
water_probability = model.predict_proba(table[list(feature_names())])[:, 1]

spark_model = make_spark_classifier(num_workers=8).fit(pixels)   # pixels: a Spark DataFrame
```

Both constructors share one set of hyperparameters (`PARAMS`): trees of depth
8, learning rate 0.1, histogram splits, each tree grown on 80% of the rows and
80% of the features. The default is 400 trees; the single-machine trainer
stops earlier, when the validation loss stops improving.

Water is about a tenth of the pixels. If the training rows are sampled to
balance the classes, the predicted probabilities run high, and the cut-off
between water and not water has to be chosen on validation chips instead of
being left at 0.5.

### U-Net

`floodmap/models/unet.py`

A convolutional network that takes a whole chip and returns a water logit for
every pixel. Where XGBoost is handed its context as features, the U-Net learns
its own: the encoder halves the resolution four times so that deep layers see a
wide area, and the decoder brings it back to full resolution. At each step the
decoder is also given the encoder's output from the same resolution (the skip
connections), which is what keeps the water edges sharp.

| Stage | Size for a 512 x 512 chip | Channels |
|---|---|---|
| input | 512 | 2 (VV, VH) or 15 (plus 13 Sentinel-2 bands) |
| encoder 1 to 4 | 512, 256, 128, 64 | 32, 64, 128, 256 |
| bottleneck | 32 | 512 |
| decoder 4 to 1 | 64, 128, 256, 512 | 256, 128, 64, 32 |
| output | 512 | 1 logit |

7.8 million parameters at the default size. Inputs are standardized per band
with missing pixels set to 0. Height and width must be divisible by 16, so a
network trained on 256 x 256 crops runs unchanged on full chips.

```python
import torch
from floodmap.models.unet import UNet, masked_bce_dice

model = UNet(in_channels=2)                           # 15 for Sentinel-1 + Sentinel-2
logits = model(x)[:, 0]                               # x: (N, 2, H, W) -> logits: (N, H, W)
loss = masked_bce_dice(logits, target, valid)         # target and valid: (N, H, W)
water_probability = torch.sigmoid(logits)
```

`masked_bce_dice` is binary cross-entropy plus soft Dice. `valid` marks the
pixels that have both a label and radar data; the rest do not count. The Dice
term scores overlap with the true water rather than per-pixel error, so the
loss is not dominated by the dry nine tenths of the pixels.

## Scoring

`floodmap/metrics.py` scores every model the same way, from its per-pixel water
probabilities.

- **IoU** is for the water class, pooled over pixels: TP / (TP + FP + FN)
  summed over all scored chips. It is not a mean of per-chip IoUs, so it is not
  directly comparable to the mean IoU in the Sen1Floods11 paper.
- **Threshold.** A pixel is called water when its probability reaches a
  threshold. Every threshold from 0.05 to 0.95 is scored in one pass and the
  one with the best validation IoU is used.
- **Flooded area** leaves out JRC permanent water, so a river in its normal
  bed does not count as flood.
- **Per event and per chip.** The same counts give IoU for each flood event
  and a row per chip with its true and predicted flooded area and the mean
  uncertainty of its predictions. That per-chip table is the input to the
  triage list: `python scripts/triage.py --run results/<run>` ranks the chips
  by predicted flooded share and flags the least certain 15% for review.

```python
from floodmap.metrics import score_chips

scores = score_chips(predictions, reader)       # predictions: (chip id, probability map) pairs
threshold = scores.best_threshold()
scores.pooled(threshold).iou
scores.per_event(threshold)                     # {event: counts with .iou, .precision, .recall}
scores.chip_table(threshold)                    # one row per chip
```

```bash
python scripts/score_otsu.py        # the dataset's own Otsu labels: validation IoU 0.507
python scripts/score_ndwi.py        # NDWI threshold on Sentinel-2: validation IoU 0.712
python scripts/compare_models.py    # Markdown table of every run under results/
```

The Otsu labels are a plain threshold on the radar image and need no training.
They are the reference a trained model has to beat. Runs write to `results/`,
which git ignores.

When a setting is repeated with several seeds, end each run's folder name in
`_s<seed>` (`--out results/unet_hand_s0`, `_s1`, ...). Then
`python scripts/compare_models.py --seeds` prints one row per setting: mean
IoU over the seeds, the standard deviation, and the lowest and highest run.
`--results` points it at runs kept outside the repository.

## Training

Each trainer fits on the training chips, scores every validation chip, picks
the threshold with the best validation IoU, and writes a folder under
`results/`:

| File | Contents |
|---|---|
| `metrics.json` | settings, validation IoU, precision and recall, per-event breakdown, threshold sweep |
| `chips_valid.csv` | one row per chip: true and predicted flooded area, IoU, mean uncertainty |
| `model.json` or `best.pt` | the trained model |

`--final` also scores the test chips and Bolivia. Use it once, for the model
the team has chosen, and not while comparing models.

### XGBoost

```bash
python scripts/train_xgboost.py                 # Sentinel-1 features
python scripts/train_xgboost.py --optical       # + NDWI and MNDWI
```

The model comes from `make_classifier`. The script samples 5 million training
pixels from the chips, half of them water, and stops adding trees when the log
loss on a sample of validation pixels stops improving. It takes under a minute
with a GPU; `--device cpu` works without one. `--train-parquet DIR` trains on a
pixel table instead of sampling the chips.

### XGBoost on Spark

For Spark/YARN training through the node manager assigned to your CSU lab
cluster account, including baseline, validation tuning, and weak-data
sensitivity experiments, see
[Reproducing the Spark XGBoost experiments](docs/XGBOOST_EXPERIMENTS.md).

```bash
pip install -e ".[spark]"                       # also needs Java 17
python scripts/export_pixel_table.py --split train --out ~/data/pixels/train   # 57.3M rows, 2.7 GB
python scripts/export_pixel_table.py --split valid --out ~/data/pixels/valid   # 20.3M rows, 1.3 GB
zip -r floodmap.zip floodmap                    # ship the package to executors
spark-submit --py-files floodmap.zip scripts/spark_ingest.py \
  --input-root hdfs:///user/$USER/data/sen1floods11 \
  --out hdfs:///user/$USER/data/floodmap/pixels/hand
FRACTIONS='{"0": 0.0482, "1": 0.459}'
spark-submit --master yarn --deploy-mode client scripts/train_xgboost_spark.py \
  --train hdfs:///user/$USER/data/floodmap/pixels/hand/train \
  --valid hdfs:///user/$USER/data/floodmap/pixels/hand/valid \
  --fractions "$FRACTIONS"
```

`export_pixel_table.py` is a single-machine stand-in for the Spark
preprocessing job. It writes the [pixel table](#pixel-table) with the same
columns, partitioned by event, so it can also be used to check that job's
output row for row. `spark_ingest.py` reads the hand-labeled split CSVs from
the HDFS dataset root, moves every Bolivia chip into the held-out `bolivia`
output (even if a split CSV lists it elsewhere), and writes separate
event-partitioned Parquet directories for `train`, `valid`, `test`, and
`bolivia`. It decodes the HDFS GeoTIFF bytes with Rasterio on Spark executors.
Use `--optical` to add NDWI/MNDWI; otherwise the job reads only Sentinel-1,
labels, and JRC permanent water. The `floodmap` package must be available to
executors, for example through `--py-files floodmap.zip` or an environment
where it is installed. Executors also need the project's Python dependencies,
including Rasterio and PyArrow. `--overwrite` is required to replace existing
output.

To export the weak chips, first download them with `--no-s2 --weak` if they
are not already present, copy `v1.1/data/flood_events/WeaklyLabeled` into the
same HDFS dataset root, then run one job per automatic-label source:

```bash
spark-submit --master yarn --deploy-mode client --py-files floodmap.zip \
  scripts/spark_ingest.py \
  --input-root hdfs:///user/$USER/data/sen1floods11 \
  --out hdfs:///user/$USER/data/floodmap/pixels \
  --splits weak --weak-labels otsu

spark-submit --master yarn --deploy-mode client --py-files floodmap.zip \
  scripts/spark_ingest.py \
  --input-root hdfs:///user/$USER/data/sen1floods11 \
  --out hdfs:///user/$USER/data/floodmap/pixels \
  --splits weak --weak-labels s2index
```

These produce `weak_otsu` and `weak_s2index` Parquet directories respectively.
Both exclude weak chips from Bolivia. Weak tables do not contain `perm_water`
because the JRC mask is supplied only for hand-labeled chips. Run the two
label-source jobs only if you want to compare both weak-label strategies; they
are separate tables, not rows to concatenate as independent examples.

- The model comes from `make_spark_classifier`, with the same hyperparameters
  as the single-machine one.
- Keep the tables unsampled and let `--fractions` do the sampling. It applies
  `sampleBy` to the rows a model trains on and leaves every scored row alone.
  Scoring a class-balanced table overstates precision and IoU, because most of
  the dry pixels are missing from it. The fractions above give a sample of the
  size and mix the single-machine script uses, about 5 million rows, half
  water; the exact values are `sample_fractions` in
  `results/xgboost_s1/metrics.json`.
- Scoring is one Spark aggregation to per-chip counts, so no pixel-level data
  reaches the driver.
- `--leave-one-event-out` trains one model per training event, on all the
  other events, and scores it on every pixel of the event left out. It writes
  `leave_one_event_out.json`.
- The saved `model.json` loads with plain XGBoost, so a model trained on the
  cluster can be used without Spark.
- The reference XGBoost scores were produced in single-machine Spark mode. For the
  cluster experiment commands below, run with YARN and ensure `floodmap`,
  XGBoost, and its dependencies are available to the driver and executors.

#### Hand/weak XGBoost experiments and Bolivia predictions

The Spark trainer can allocate a fixed training budget by label and source.
For example, `--train-rows 5000000 --water-share 0.5 --weak-share 0.25` targets
5 million rows with a 50/50 water mix, one quarter sampled from the weak table
and the rest from hand labels. Sampling is stratified independently within
each source and class. Repeat each setting with several seeds and distinct
`--out` paths. For an initial tuning search on hand-only data, try the six
`--max-depth` / `--learning-rate` pairs from depths 4, 6, 8 and rates 0.05,
0.1 at 400 rounds. Then try 200, 400, 800 rounds for the best pair. Keep
`--min-child-weight` at 10 initially. Choose using validation IoU, then keep
the selected hyperparameters fixed while measuring the effect of weak-data
share.

```bash
HAND=hdfs:///user/$USER/data/floodmap/pixels/hand
WEAK=hdfs:///user/$USER/data/floodmap/pixels/weak_otsu
SPARK_PYTHON="$HOME/venvs/floodmap-ingest/bin/python"
export PYSPARK_DRIVER_PYTHON="$SPARK_PYTHON"
export PYSPARK_PYTHON="$SPARK_PYTHON"
SPARK_ARGS=(
  --master yarn --deploy-mode client
  --num-executors 4 --executor-cores 4 --executor-memory 4G
  --conf spark.executor.memoryOverhead=1G
  --conf "spark.pyspark.python=$SPARK_PYTHON"
  --py-files floodmap.zip
)

# Hand-only baseline; repeat with --seed 1 and --seed 2 in separate --out dirs.
spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
  --train "$HAND/train" --valid "$HAND/valid" \
  --train-rows 5000000 --water-share 0.5 \
  --max-depth 6 --learning-rate 0.1 --rounds 400 \
  --seed 0 --out results/xgb_hand_s0

# One hand/weak mixture; sweep --weak-share 0.25, 0.5, 0.75 and repeat seeds.
spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
  --train "$HAND/train" --weak-train "$WEAK" --valid "$HAND/valid" \
  --train-rows 5000000 --water-share 0.5 --weak-share 0.5 \
  --max-depth 6 --learning-rate 0.1 --rounds 400 \
  --seed 0 --out results/xgb_weak50_s0
```

Only after choosing the final configuration on validation, score test and
Bolivia at its validation-selected threshold and write Bolivia per-pixel
probabilities for the dashboard:

```bash
spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
  --train "$HAND/train" --weak-train "$WEAK" \
  --valid "$HAND/valid" --test "$HAND/test" --bolivia "$HAND/bolivia" \
  --train-rows 5000000 --water-share 0.5 --weak-share 0.5 \
  --max-depth 6 --learning-rate 0.1 --rounds 400 --seed 0 \
  --out results/xgb_weak50_final \
  --final \
  --bolivia-predictions hdfs:///user/$USER/data/floodmap/predictions/bolivia/xgb_weak50
```

The predictions Parquet contains one row per valid evaluated pixel:
`chip_id`, `event`, `row`, `col`, reference `label`, probability `p_water`,
thresholded `pred_water`, and `perm_water` when available. It is intended for
post-selection analysis and dashboard rendering; do not use Bolivia results
to retune the model. The model and metrics are written under the `--out` directory on the
submitting node. Copy that directory to HDFS if it needs to persist beyond
the node's workspace:

```bash
hadoop fs -mkdir -p "/user/$USER/data/floodmap/models"
hadoop fs -put results/xgb_weak50_final "/user/$USER/data/floodmap/models/"
```

### U-Net

```bash
python scripts/train_unet.py                    # Sentinel-1
python scripts/train_unet.py --inputs s1s2      # Sentinel-1 + Sentinel-2
```

The network trains for 40 epochs on random 256 x 256 crops with flips and
quarter turns, is scored on whole validation chips after every epoch, and the
best epoch is kept. On one 16 GB GPU the Sentinel-1 run takes about 2 minutes
and the Sentinel-1 + Sentinel-2 run about 9. `floodmap/segmentation.py` holds
the chip dataset and `load_unet`, which rebuilds a trained network from
`best.pt`.

The weakly labeled chips (`download_data.py --weak`) can be used three ways:

```bash
python scripts/train_unet.py --train-on both                      # hand + weak chips in every epoch
python scripts/train_unet.py --train-on weak --weak-per-epoch 0   # weak chips only, all of them
python scripts/train_unet.py --init results/RUN/best.pt --lr 3e-4 --epochs 20   # fine-tune on hand labels
```

`--weak-labels` chooses the automatic labels: `s2index` (Sentinel-2 index
thresholds, the default) or `otsu` (Sentinel-1 Otsu threshold). Validation
always uses the hand-labeled chips. Give each of these runs its own `--out`
folder.

For the one model chosen on validation, `--final` is the one-time test and
Bolivia evaluation. It can also write the Bolivia predictions, but do not
rerun it to stage the dashboard. Use the prediction table in the
[`weights-unet-s1-final` release](docs/VISUALIZATION.md#4-get-the-selected-s2-index-weak-u-net-predictions)
and follow the folder-naming instructions there:

```bash
python scripts/train_unet.py --final --bolivia-predictions predictions/bolivia_unet
```

The folder is Parquet partitioned by event, one row per radar-valid pixel of
the Bolivia chips: `chip_id`, `event`, `row`, `col`, the reference `label`
(-1 where there is no hand label), the probability `p_water`, `pred_water`
(1 where `p_water` is at or above the validation threshold) and `perm_water`.
`floodmap/predictions.py` builds the same table from any model's probability
maps. Do not use these rows to retune a model.

A model that has had its final scoring should not go through `--final`
again. To rebuild a Bolivia table from an already-saved checkpoint, with no
training and no scoring (the release table remains the dashboard source):

```bash
python scripts/export_unet_predictions.py --checkpoint results/unet_final/best.pt --out predictions/bolivia_unet
```

### Reference results

The optical scores below predate the [B3 cloud flag](docs/EDA.md#b3-sentinel-2-cloud-flag).

Validation split: 89 chips, 20.3 million scored pixels, 11.0% water. These are
what the commands above print, to check a setup against. One run each, seed 0.

| Command | Inputs | IoU | Precision | Recall | Threshold | IoU at 0.5 |
|---|---|---|---|---|---|---|
| `train_unet.py --inputs s1s2` | Sentinel-1 + Sentinel-2 | 0.854 | 0.929 | 0.914 | 0.40 | 0.853 |
| `train_xgboost.py --optical` | Sentinel-1 + NDWI, MNDWI | 0.829 | 0.898 | 0.916 | 0.85 | 0.747 |
| `score_ndwi.py` | Sentinel-2 NDWI | 0.712 | 0.859 | 0.807 | NDWI -0.06 | n/a |
| `train_unet.py` | Sentinel-1 | 0.655 | 0.791 | 0.792 | 0.55 | 0.655 |
| `train_xgboost.py` | Sentinel-1 | 0.606 | 0.790 | 0.722 | 0.80 | 0.487 |
| `train_xgboost_spark.py` | Sentinel-1 | 0.606 | 0.788 | 0.724 | 0.80 | 0.486 |
| `score_otsu.py` | Sentinel-1 | 0.507 | 0.634 | 0.716 | n/a | 0.507 |

- The threshold matters for XGBoost. It trains on a class-balanced sample
  (50% water against 9.5% in the training chips), so at 0.5 it predicts too
  much water and scores below the Otsu reference. With the threshold chosen on
  validation it gains 0.12 IoU.
- The single-machine and Spark runs agree to within 0.001. They share the
  features and hyperparameters but not the code that trains or scores, so the
  match checks both.
- The U-Net figures are from the best epoch, chosen on the same chips they
  are reported on, so they are a little high. The mean over the last 10 epochs
  is 0.629 on Sentinel-1 and 0.847 with Sentinel-2.
- Validation IoU moves by about 0.01 from one U-Net epoch to the next, so a
  difference of 0.02 between two runs is not yet evidence of anything.
- Over six seeds the Sentinel-1 U-Net scores 0.652 on hand labels and 0.668
  with weak chips added, trained against their S2-index labels (`--train-on
  both --weak-labels s2index --weak-per-epoch 1008`). Its input stays
  Sentinel-1 only. Otsu weak labels lower the score instead.
  The full weak-label study is in `docs/UNET_EXPERIMENTS.md`; final model
  comparisons are in `docs/RESULTS.md`.
- Sentinel-2 adds about 0.2 IoU to either model. Three cautions before leaning
  on that: the hand labels were drawn with the optical image in view, no cloud
  mask is applied yet, and optical imagery is often missing under cloud during
  a flood.

## Layout

```text
.
├── artifacts/              # shared metadata and saved EDA/evaluation artifacts
├── data/                    # optional inputs and dashboard staging (git-ignored)
├── docs/                    # experiment reports, results, and project guides
├── figures/                 # generated EDA plots and the dashboard screenshot
├── floodmap/                # reusable Python package
│   ├── models/              # U-Net and XGBoost model implementations
│   ├── data.py              # dataset splits, chip reading, valid-pixel rules
│   ├── features.py          # tabular model features
│   ├── metrics.py           # pooled, per-event, and per-chip metrics
│   ├── segmentation.py      # U-Net datasets, scoring, and checkpoint loading
│   ├── tabular.py           # pixel-table model scoring
│   ├── predictions.py       # per-pixel prediction tables
│   ├── triage.py            # ranked triage list with a review flag
│   ├── dashboard_data.py    # dashboard raster loading and rendering
│   └── dashboard_triage.py  # dashboard triage rows, map colors and chip selection
├── results/                 # generated model checkpoints and run outputs (git-ignored)
├── scripts/                 # data, training, scoring, and EDA entry points
│   ├── cluster/             # CSU Spark/YARN setup and run helpers
│   └── visualization/       # dashboard app and Bolivia data staging
├── tests/                   # unit and integration tests
├── pyproject.toml           # package metadata and dependencies
└── README.md
```

The `data/` and `results/` paths are user-populated working directories and
may not exist in a fresh checkout. They are git-ignored. Experiment details
are in `docs/UNET_EXPERIMENTS.md` and `docs/XGBOOST_EXPERIMENTS.md`, while
`docs/RESULTS.md` consolidates final model and Otsu comparisons.
