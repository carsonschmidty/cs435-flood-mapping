# Preparing data for the S1 Bolivia dashboard

The dashboard covers the 15 Bolivia event chips, not continuous coverage of
the whole country. It uses Sentinel-1 VV/VH as its image layer and can switch
between the dataset's Otsu baseline, XGBoost, and U-Net predictions. The
hand labels and JRC permanent-water mask are reference layers for later
comparison.

The dashboard displays Sentinel-1 imagery, and both final models use
Sentinel-1 as their input. The selected XGBoost model uses 25% S2-index weak
training labels, and the selected U-Net uses hand crops plus S2-index weak
crops; neither model uses Sentinel-2 image features. A hand-only U-Net
comparison can also be displayed when its prediction table is staged. See
[RESULTS.md](./RESULTS.md).

## Repository scripts and required outputs

- `artifacts/chips.csv` lists the 15 Bolivia chip IDs, centers, event names,
  dates, and split.
- `scripts/visualization/stage_bolivia_data.py` copies the Bolivia S1 imagery,
  hand labels, JRC masks, and Otsu labels from HDFS when run.
- The XGBoost and U-Net `--final` flows score the test and Bolivia splits after
  model selection. Their optional `--bolivia-predictions` output can be used
  by the dashboard.

## 1. Stage the Bolivia rasters

From the project root, run this command in an environment configured to access
HDFS through the node manager assigned to your CSU lab cluster account. The
command creates the staging output under the git-ignored `data/` path; that
directory is not included in a fresh checkout:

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
use a different HDFS path or staging destination:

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

The highest mean validation IoU among the XGBoost sensitivity settings came
from replacing 25% of the hand rows with S2-index weak rows (0.606776 versus
0.606481 for hand-only). The difference is very small. The selected model
uses S1 features, depth 8, learning rate 0.05, 400 rounds, a 5-million-row
sample, and a 50/50 class balance.

```bash
HAND="hdfs:///user/$USER/data/floodmap/pixels/hand"
WEAK_S2="hdfs:///user/$USER/data/floodmap/pixels/weak_s2index"
XGB_PRED="hdfs:///user/$USER/data/floodmap/predictions/bolivia/xgb_s2index_replace25_d8_lr0.05_r400_s0"

spark-submit "${SPARK_ARGS[@]}" scripts/train_xgboost_spark.py \
  --train "$HAND/train" \
  --weak-train "$WEAK_S2" \
  --valid "$HAND/valid" \
  --test "$HAND/test" \
  --bolivia "$HAND/bolivia" \
  --bolivia-full "$BOLIVIA_FULL/bolivia" \
  --train-rows 5000000 --water-share 0.5 --weak-share 0.25 \
  --max-depth 8 --learning-rate 0.05 --rounds 400 --seed 0 \
  --out results/xgb_final_s2index_replace25_s0 \
  --final --bolivia-predictions "$XGB_PRED"
```

`--final` evaluates the held-out test and Bolivia splits using the threshold
chosen on validation. `--bolivia-predictions` writes probabilities and
thresholded predictions for all radar-valid pixels; unlabeled reference
values remain `-1`. The recorded run wrote its outputs under
`results/xgb_final_s2index_replace25_s0`; those generated files are not
guaranteed to be present in another checkout. Use a new HDFS prediction
destination for any additional final run.

Copy the XGBoost output into the staged dashboard data after the Spark job
succeeds:

```bash
DASH="$PWD/data/floodmap-dashboard/bolivia"
XGB_PRED="hdfs:///user/$USER/data/floodmap/predictions/bolivia/xgb_s2index_replace25_d8_lr0.05_r400_s0"
hadoop fs -ls "$XGB_PRED"
mkdir -p "$DASH/predictions"
hadoop fs -get "$XGB_PRED" "$DASH/predictions/xgboost_s2index_replace25"
```

`XGB_PRED` must match the path passed to `--bolivia-predictions` in the
successful XGBoost final run. The `hadoop fs -ls` check should show that
directory before copying. Validate the staged predictions before making them
the active `predictions/xgboost` overlay. Preserve any existing overlay under
a different name rather than overwriting it. In the recorded setup, a
hand-only overlay was kept as `predictions/xgboost_hand_only`; generated
prediction folders are not included in the repository.

## 4. Get the selected S2-index weak U-Net predictions

The selected U-Net uses all hand crops plus 1,008 S2-index weak crops per
epoch. Its input is Sentinel-1 VV/VH only;
Sentinel-2 was used to generate the weak target masks, not as model input.
The benchmark settings and validation experiments are in
[UNET_EXPERIMENTS.md](./UNET_EXPERIMENTS.md); final model scores are in
[RESULTS.md](./RESULTS.md).

This model is already trained and has had its one scoring on test and Bolivia
(validation IoU 0.672, test 0.682, Bolivia 0.675 at threshold 0.30). Do not
train it again for the dashboard. A second `train_unet.py --final` run scores
the held-out chips again and gives slightly different weights on every
machine, so the dashboard would no longer show the model in `RESULTS.md`.

Its weights and its Bolivia prediction table are in the
[`weights-unet-s1-final` release](https://github.com/carsonschmidty/cs435-flood-mapping/releases/tag/weights-unet-s1-final).
Download `cs435-unet-s1-final.zip` from that page, or with the GitHub CLI,
unpack it, and copy the table into the folder the dashboard reads for its
`U-Net` option:

```bash
DASH="$PWD/data/floodmap-dashboard/bolivia"
RELEASE="$PWD/data/unet-release"
gh release download weights-unet-s1-final --pattern cs435-unet-s1-final.zip --dir "$RELEASE"
python -m zipfile -e "$RELEASE/cs435-unet-s1-final.zip" "$RELEASE"
mkdir -p "$DASH/predictions"
cp -r "$RELEASE/cs435-unet-s1-final/predictions/unet" "$DASH/predictions/unet_s2index_weak1008"
```

Mind the folder name. The archive calls the table `predictions/unet`, and its
own README was written before the dashboard had two U-Net options. The
dashboard lists `predictions/unet_s2index_weak1008` as `U-Net` and
`predictions/unet` as `U-Net (hand-only)`. The hand-only table comes from a
separate hand-only run and is not in the release; that option appears only if
the folder exists.

The table has 3,525,956 rows, one for every radar-valid pixel of the 15
chips, with `label=-1` where no reference label exists. Nothing else is
needed for the `U-Net` overlay.

### Project environment

The dashboard in step 6 and the rebuild below both run in this environment.
Use a writable Python environment with PyTorch available, then install the
runtime dependencies and the project package:

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install rasterio "pyarrow==20.0.0"
python -m pip install --no-deps -e .
python -c "import floodmap, torch, rasterio, pyarrow; print('device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
```

### Rebuilding the table from the weights

Only needed if the table has to be made again. This trains nothing. It applies
the saved weights and their stored threshold to the 15 Bolivia chips, so it
needs the hand-labeled dataset locally and the environment above. A CPU is
enough.

```bash
DATA_ROOT="$PWD/data/sen1floods11"
python scripts/download_data.py --root "$DATA_ROOT" --no-s2      # skip if the hand-labeled data is already there
export SEN1FLOODS11_ROOT="$DATA_ROOT"

python scripts/export_unet_predictions.py \
  --checkpoint "$RELEASE/cs435-unet-s1-final/best.pt" \
  --out "$DASH/predictions/unet_s2index_weak1008"
```

The output folder must be new. A rebuilt table gives the same Bolivia IoU and
can differ from the released one in a few dozen pixels out of 3.5 million,
from floating-point differences between machines.

## 5. Check the staged data and outputs

There should be 15 TIFFs in each staged raster folder. Each chip is
512-by-512; use the S1 GeoTIFF's CRS and transform when aligning pixel
overlays. Keep each model's `metrics.json` and the selected threshold with the
prediction files. Prediction rows are keyed by `chip_id`, `row`, and `col`;
`label=-1` denotes an unlabeled reference pixel, not a missing prediction.

The dashboard uses S1 as the base layer, the Otsu TIFF as the baseline, and
any staged XGBoost and U-Net Parquet outputs as selectable overlays. A
hand-only U-Net overlay appears alongside the S2-index weak U-Net when its
prediction table is staged. No inference needs to run inside the dashboard.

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

With **Side by side** ticked in the sidebar (the default), the page shows the
plain radar image, the selected overlay and the hand labels next to each
other. Untick it for one large image.

The **Triage list** page in the sidebar navigation shows, for the selected
model:

- the chips ranked by predicted flooded share, with the least certain ones
  marked Review (`floodmap.triage`, the same rule as `scripts/triage.py`);
- a map of the chip centres, coloured by the same share, with a thick outline
  on the chips marked Review;
- the radar image, the prediction and the hand label side by side for the chip
  chosen in the list, on the map or in the drop-down.

The list is computed from the staged prediction table on the hand-labeled
pixels, so it matches `triage_bolivia.csv` for the same model. It needs at
least one prediction folder.
