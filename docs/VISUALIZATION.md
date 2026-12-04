# Preparing data for the S1 Bolivia dashboard

The dashboard covers the 15 Bolivia event chips, not continuous coverage of
the whole country. It uses Sentinel-1 VV/VH as its image layer and can switch
between the dataset's Otsu baseline, XGBoost, and U-Net predictions. The
hand labels and JRC permanent-water mask are reference layers for later
comparison.

The dashboard and both final models use no Sentinel-2 data. For U-Net, use the
best experiment setting that also avoids S2-derived weak labels: train on
hand-labeled chips only. This scored 0.652 mean validation IoU; the slightly
higher hand-plus-S2-index-weak result is excluded by this data constraint.
See [RESULTS.md](./RESULTS.md).

## What is already available

- `artifacts/chips.csv` lists the 15 Bolivia chip IDs, centers, event names,
  dates, and split.
- `scripts/visualization/stage_bolivia_data.py` copies the Bolivia S1 imagery,
  hand labels, JRC masks, and Otsu labels from HDFS.
- The XGBoost and U-Net `--final` flows score the test and Bolivia splits after
  model selection. Their optional `--bolivia-predictions` output is the
  dashboard hand-off.

## 1. Stage the Bolivia rasters

Run on Frankfort from the project root. The dashboard data is kept in the
project's git-ignored `data/` directory, not in your home directory:

```bash
DASH="$PWD/data/floodmap-dashboard/bolivia"

python scripts/visualization/stage_bolivia_data.py --out "$DASH"
```

This is also the staging script's default if `--out` is omitted:

```text
bolivia/
├── chips.csv
├── S1Hand/
├── LabelHand/
├── JRCWaterHand/
└── S1OtsuLabelHand/
```

Existing raster files are skipped, so an interrupted stage can be resumed. To
use a different HDFS path or local destination:

```bash
python scripts/visualization/stage_bolivia_data.py \
  --hdfs-root "hdfs:///user/$USER/data/sen1floods11/v1.1/data/flood_events/HandLabeled" \
  --out "$DASH"
```

The baseline is `S1OtsuLabelHand`; it is not the weak Otsu training set. The
staging script copies source rasters only, not model predictions or the
full weakly labeled training set.

## 2. Build an all-radar-pixel Bolivia table for XGBoost inference

The regular hand Parquet table omits pixels whose hand label is `-1`. The
XGBoost final run still uses that table to calculate Bolivia metrics, but it
needs a second table for dashboard inference so it can predict every pixel
with valid VV and VH. This extra ingest retains unlabeled pixels and sets
their `label` to `-1`.

Run the Spark setup from
[XGBOOST_EXPERIMENTS.md](./XGBOOST_EXPERIMENTS.md) in the same terminal
session as this command. That setup creates `floodmap.zip` and defines
`SPARK_ARGS` with `--py-files floodmap.zip`, which makes the `floodmap`
package available to the Spark driver and executors. 

```bash
zip -r floodmap.zip floodmap
```

Then run:

```bash
INPUT_ROOT="hdfs:///user/$USER/data/sen1floods11"
BOLIVIA_FULL="hdfs:///user/$USER/data/floodmap/pixels/bolivia_full"

spark-submit "${SPARK_ARGS[@]}" scripts/spark_ingest.py \
  --input-root "$INPUT_ROOT" \
  --out "$BOLIVIA_FULL" \
  --splits bolivia \
  --include-unlabeled
```

This writes `$BOLIVIA_FULL/bolivia`. The option is restricted to the Bolivia
split so unlabeled rows cannot accidentally enter normal training tables.

## 3. Run the final XGBoost model

The sensitivity experiment favored hand-only training; adding weak Otsu rows
reduced validation IoU. Use the selected depth-8, learning-rate-0.05,
400-round setting and the existing 5-million-row, 50/50 class sampling
budget. Do not include `--weak-train`.

```bash
HAND="hdfs:///user/$USER/data/floodmap/pixels/hand"
XGB_PRED="hdfs:///user/$USER/data/floodmap/predictions/bolivia/xgb_hand_d8_lr0.05_r400_s0"

spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
  --train "$HAND/train" \
  --valid "$HAND/valid" \
  --test "$HAND/test" \
  --bolivia "$HAND/bolivia" \
  --bolivia-full "$BOLIVIA_FULL/bolivia" \
  --train-rows 5000000 --water-share 0.5 \
  --max-depth 8 --learning-rate 0.05 --rounds 400 --seed 0 \
  --out results/xgb_final_bolivia_s0 \
  --final --bolivia-predictions "$XGB_PRED"
```

`--final` evaluates the held-out test and Bolivia splits using the threshold
chosen on validation. `--bolivia-predictions` writes probabilities and
thresholded predictions for all radar-valid pixels; unlabeled reference
values remain `-1`. Use a new HDFS prediction destination for each final run.

Copy the XGBoost output to the staged local data after the Spark job succeeds:

```bash
DASH="$PWD/data/floodmap-dashboard/bolivia"
XGB_PRED="hdfs:///user/$USER/data/floodmap/predictions/bolivia/xgb_hand_d8_lr0.05_r400_s0"
hadoop fs -ls "$XGB_PRED"
mkdir -p "$DASH/predictions"
hadoop fs -get "$XGB_PRED" "$DASH/predictions/xgboost"
```

`XGB_PRED` must match the path passed to `--bolivia-predictions` in the
successful XGBoost final run. The `hadoop fs -ls` check should show that
directory before copying. Choose a new local destination if
`predictions/xgboost` already exists.

## 4. Run the selected no-S2 U-Net

Use the hand-only setting from the U-Net experiments. It is the strongest
setting in `RESULTS.md` that uses neither Sentinel-2 imagery nor
S2-derived weak labels. This needs the local hand-labeled dataset and split
metadata, but no weak-label rasters or Sentinel-2 data. Training works on CPU;
a GPU is optional and only affects runtime. Point `SEN1FLOODS11_ROOT` at the
local dataset.

The dashboard staging folder contains only the 15 Bolivia chips; it is not
enough to train the U-Net, which also needs the hand-labeled train and
validation chips. The benchmark settings and results are in
[RESULTS.md](./RESULTS.md); the project environment and data downloader are
described in [README.md](../README.md).

The system Python is read-only, so don't install into it. From the project
root, create a writable environment that can reuse its installed PyTorch,
then install only the U-Net runtime dependencies and the local package.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install rasterio "pyarrow==20.0.0"
python -m pip install --no-deps -e .
python -c "import floodmap, torch, rasterio, pyarrow; print('device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
```

The trainer uses CUDA when available and otherwise runs on CPU, which may take
longer. The `pin_memory` warning is expected on CPU and does not indicate a
training failure.

Download the hand-labeled dataset without Sentinel-2 or weak-label data into
the git-ignored project `data/` directory. If you already have this dataset
locally, skip the download and set `SEN1FLOODS11_ROOT` to its root instead.

```bash
DATA_ROOT="$PWD/data/sen1floods11"
python scripts/download_data.py --root "$DATA_ROOT" --no-s2
export SEN1FLOODS11_ROOT="$DATA_ROOT"
```

```bash
export SEN1FLOODS11_ROOT="$PWD/data/sen1floods11"
DASH="$PWD/data/floodmap-dashboard/bolivia"
mkdir -p "$DASH/predictions"

python scripts/train_unet.py \
  --inputs s1 \
  --train-on hand \
  --seed 0 \
  --out results/unet_hand_final_bolivia_s0 \
  --final \
  --bolivia-predictions "$DASH/predictions/unet"
```

This run retrains the selected configuration, selects its threshold on
validation, and scores the held-out test and Bolivia chips once. The saved
U-Net Parquet contains all radar-valid Bolivia pixels; hand labels are `-1`
where no reference label exists. Use a new output directory for each run.

## 5. Check the staged data and outputs

There should be 15 TIFFs in each staged raster folder. Each chip is
512-by-512; use the S1 GeoTIFF's CRS and transform when aligning pixel
overlays. Keep each model's `metrics.json` and the selected threshold with the
prediction files. Prediction rows are keyed by `chip_id`, `row`, and `col`;
`label=-1` denotes an unlabeled reference pixel, not a missing prediction.

The dashboard can now use S1 as the base layer, the Otsu TIFF as the baseline,
and the two Parquet outputs as selectable model overlays. No inference needs
to run inside the dashboard.

## 6. Run the dashboard

From the project root and with the project environment activated, install
Streamlit if it is not already available:

```bash
python -m pip install "streamlit>=1.50"
```

Run the app:

```bash
streamlit run scripts/visualization/app.py
```

It defaults to `data/floodmap-dashboard/bolivia/` and discovers the available
XGBoost and U-Net prediction folders there. To use a different staged data
folder, set `FLOODMAP_DASHBOARD_DATA` before starting Streamlit. The sidebar
lets you select a chip, VV/VH or a false-color S1 composite, and one overlay:
Otsu, XGBoost, U-Net, hand labels, or permanent water. Model overlays can show
the saved binary prediction or per-pixel probability. Bolivia IoU, precision,
and recall are displayed against hand-labeled pixels for reference only; the
dashboard does not tune thresholds or run model inference.
