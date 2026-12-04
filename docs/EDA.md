# Exploratory data analysis: B1 and B2

Roadmap steps **B1** (water share and no-data rate per event) and **B2** (VV and
VH backscatter for water and not water), computed on the hand-labeled
Sen1Floods11 v1.1 chips.

```bash
python scripts/eda_counts.py --a8-reference <A8 pixel_stats.json>   # about 10 s, needs the data
pip install -e ".[eda]" && python scripts/plot_eda.py                     # figures from the CSVs, no data needed
```

The A8 reference file is `artifacts/a8/local_pixel_stats.json`. Use the
committed file from the checkout or provide the equivalent reference artifact
with `--a8-reference`.

## Data, splits and provenance

| | |
|---|---|
| Inputs | `HandLabeled/S1Hand` and `HandLabeled/LabelHand` GeoTIFFs, read with `floodmap.data.ChipReader` |
| Splits | the dataset's own `train` (252 chips) and `valid` (89 chips) files, unchanged |
| Excluded | `test` and the held-out `bolivia` event: they must not shape modelling decisions, and the script refuses them (see "Why 10 events, not 11") |
| Sampling | **none**: every pixel of every chip is counted |
| Valid pixel | `floodmap.data.valid_mask`: label is not -1 and both radar bands are finite |
| Memory | one chip at a time; B2 keeps fixed 0.1 dB histograms from -60 to 20 dB (out-of-range pixels are counted separately in `b2_summary.csv`) |
| Record | `artifacts/eda/provenance.json`: commit, split-file hashes, options, software, A8 cross-check |

**Cross-check with A8.** The valid-pixel and water counts of all 341 train and
valid chips match the A8 reference exactly (0 mismatches). Train has
57,279,257 valid pixels, the 57.3M rows expected of the unsampled pixel table.

## Why 10 events, not 11

The roadmap's B1 "done when" says 11 events. Sen1Floods11's hand-labeled set
has 11 flood events, but the 11th, **Bolivia**, is the project's unseen-event
test (`floodmap.data.HELD_OUT_EVENT`). All 15 Bolivia chips are in the
dataset's own `flood_bolivia_data.csv`; none are in the train or valid split
files. The EDA reads only train and valid, so it covers the other 10 events:
Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka
and USA. That is deliberate. B1 and B2 feed modelling decisions (sampling
rates, thresholds), and looking at Bolivia's water share, no-data rate or
backscatter would leak the held-out event into them. The test split is left
out for the same reason. Bolivia's B1 numbers can be added to the final report
after E4, when the held-out data is scored once.

## B1: water share and no-data rate

Water share = water pixels / valid pixels (the pixels models see). No-data
rate = invalid pixels / **all** raster pixels (512 x 512 per chip), so an
event with many unlabeled pixels is not hidden by a smaller denominator.
Invalid = unlabeled (label -1) + labeled but missing a radar band.

| Split | Chips | Pixels | Valid | Water | Water share | Unlabeled | Labeled, no radar | No-data rate |
|---|---|---|---|---|---|---|---|---|
| train | 252 | 66,060,288 | 57,279,257 | 5,446,678 | 9.51% | 8,756,881 | 24,150 | 13.29% |
| valid | 89 | 23,330,816 | 20,274,154 | 2,231,206 | 11.01% | 3,036,091 | 20,571 | 13.10% |

Per event (`artifacts/eda/b1_events.csv`; per chip in `b1_chips.csv`):

| Train event | Chips | Valid | Water | Water share | No-data rate | | Valid event water share | No-data rate |
|---|---|---|---|---|---|---|---|---|
| Ghana | 31 | 5,201,967 | 144,891 | 2.79% | 35.99% | | 14.12% | 35.76% |
| India | 40 | 8,788,754 | 727,230 | 8.27% | 16.18% | | 14.83% | 19.91% |
| Mekong | 18 | 4,342,569 | 1,302,411 | 29.99% | 7.97% | | 15.53% | 15.18% |
| Nigeria | 10 | 2,310,972 | 555,306 | 24.03% | 11.84% | | 27.75% | 7.30% |
| Pakistan | 16 | 3,159,303 | 125,307 | 3.97% | 24.68% | | 7.12% | 29.51% |
| Paraguay | 39 | 9,789,982 | 785,700 | 8.03% | 4.24% | | 10.39% | 2.42% |
| Somalia | 15 | 2,987,449 | 220,578 | 7.38% | 24.03% | | 4.02% | 19.13% |
| Spain | 18 | 4,673,524 | 386,487 | 8.27% | 0.96% | | 17.66% | 0.02% |
| Sri-Lanka | 24 | 5,714,176 | 620,149 | 10.85% | 9.18% | | 7.97% | 6.96% |
| USA | 41 | 10,310,561 | 578,619 | 5.61% | 4.07% | | 3.02% | 0.31% |

Four chips have no valid pixel at all; every pixel is unlabeled:
`Ghana_26376` (train), `Ghana_5079`, `Ghana_234935`, `Ghana_277` (valid).

Figures: `figures/eda/b1_water_share_by_event.png`, `figures/eda/b1_nodata_rate_by_event.png`.

## B2: VV and VH by class

Train split, every valid pixel, raw dB from `S1Hand` (before the 0.1–99.9
percentile clip that `floodmap.features` applies). Mean and std are exact
(float64 sums); percentiles are read off the 0.1 dB histogram, so they are
exact to 0.1 dB. Valid-split rows are in `b2_summary.csv`.

| Band | Class | Pixels | Mean dB | Std dB | p05 | Median | p95 |
|---|---|---|---|---|---|---|---|
| VV | water | 5,446,678 | -16.83 | 5.80 | -25.72 | -17.15 | -7.82 |
| VV | not water | 51,832,579 | -9.78 | 3.16 | -15.12 | -9.62 | -5.10 |
| VH | water | 5,446,678 | -25.74 | 6.88 | -38.00 | -25.49 | -15.46 |
| VH | not water | 51,832,579 | -16.43 | 3.47 | -22.52 | -16.07 | -11.60 |

One cut-off per band, "water where the band is below it", chosen on train and
scored on train and valid (`b2_thresholds.csv`, pixel-pooled IoU like the rest
of the project):

| Band | Rule | Cut | IoU train | IoU valid | Precision valid | Recall valid | Class overlap (train) |
|---|---|---|---|---|---|---|---|
| VV | best IoU on train | -16.8 dB | 0.429 | 0.465 | 0.772 | 0.539 | 0.44 |
| VV | Otsu on pooled train histogram | -12.3 dB | 0.264 | 0.298 | 0.332 | 0.746 | 0.44 |
| VH | best IoU on train | -23.6 dB | 0.465 | 0.493 | 0.708 | 0.619 | 0.34 |
| VH | Otsu on pooled train histogram | -20.5 dB | 0.375 | 0.419 | 0.472 | 0.787 | 0.34 |

Class overlap is the shared area of the two class histograms (0 = fully
separate, 1 = identical).

Figures: `figures/eda/b2_vv_by_class.png`, `figures/eda/b2_vh_by_class.png`,
and both bands side by side in `figures/eda/b2_backscatter_by_class.png`.

## What the numbers say

- **Water is rare and uneven.** 9.5% of valid train pixels are water, from
  2.8% (Ghana) to 30.0% (Mekong). Class weighting or `sampleBy` is needed, and
  per-event scores will swing with the event mix.
- **Train and valid differ per event.** Ghana is 2.8% water in train and 14.1%
  in valid; Mekong 30.0% vs 15.5%; Spain 8.3% vs 17.7%. Per-event validation
  numbers rest on 4–14 chips and should be read as noisy.
- **No-data is almost entirely missing labels**, not missing radar: 8.76M of
  the 8.78M invalid train pixels are unlabeled; only 24,150 labeled pixels
  (0.04% of all pixels) lack a radar band. Ghana (36%), Pakistan (25%) and
  Somalia (24%) lose the most; Spain loses under 1%.
- **VH separates the classes better than VV**: lower overlap (0.34 vs 0.44)
  and a higher best single-cut IoU (0.47 vs 0.43 on train, 0.49 vs 0.47 on
  valid). This is why an Otsu-style threshold works at all.
- **A single global cut is not enough.** The best one reaches only 0.49
  valid IoU, below the dataset's per-chip Otsu labels (0.507) and far below
  XGBoost (0.606) and U-Net (0.655) on radar alone, which use texture and
  spatial context.
- **Otsu's cut sits too high when water is rare.** On the pooled histogram
  Otsu lands at -20.5 dB (VH) and -12.3 dB (VV), several dB above the best
  cut, trading precision for recall.
- **Water in VV is bimodal.** Besides the dark mode near -21 dB, a second
  mode near -11 dB lies inside the not-water range. It is not one event:
  14–73% of each train event's water pixels have VV above -15 dB. These are
  the pixels a backscatter threshold cannot get right.

## B3: Sentinel-2 cloud flag

The report uses the 341 hand-labeled development chips from Sen1Floods11
v1.1. For each event and split, the denominator is the valid radar-and-label
pixel count used by the pixel table. Test and Bolivia are excluded. The
per-event output is [b3_cloud_by_event.csv](../artifacts/eda/b3_cloud_by_event.csv).

On train, the 99th percentiles of the dimmest visible band (minimum of B2,
B3 and B4) and B10 cirrus were 2,206 and 859. The mask rounds those cutoffs up
to 2,300 and 900 in the source's reflectance units (0.23 and 0.09). The
visible rule requires all three bands to be bright. A strong B10 return can
flag a pixel on its own. This rule targets the upper tail of each training
distribution and retains the same cutoffs when reporting validation.

The mask flagged 866,151 of 57,279,257 train pixels (1.51%) and 116,924 of
20,274,154 validation pixels (0.58%). Event shares vary. For example, the
mask flagged 6.40% of Paraguay training pixels and 6.28% of Pakistan
validation pixels. Sen1Floods11 has no optical QA mask, so these are
heuristic flag rates. Bright surfaces may trigger the mask, and thinner
clouds may escape it. The variation supports reporting optical models as a
separate comparison and retaining radar-only results.

A visual spot check used true-color imagery, B10 and mask overlays on eight
train/validation chips from seven events, selected across flag rates and
signal types. The bright cores in `Paraguay_198534` and `Mekong_293769` were
mostly flagged. The mask picked up a strong B10 response at the edge of
`Sri-Lanka_236030` and missed much of the faint streak farther into the
chip. It also missed much of the probable thin cloud in `Ghana_128663` and
flagged some bright surface-like areas in `Pakistan_1027214`. The clear-looking
candidates `India_624341` and `Spain_8565131` received few or no flags.
This check supports using the mask as a conservative optical screen.

To rebuild the report from the dataset GeoTIFFs:

```bash
python -m scripts.eda_cloud
```

Optical Spark and single-machine pixel tables carry a Boolean `cloud` field and store
missing NDWI and MNDWI for flagged pixels. The radar inputs and valid-pixel
denominator are preserved. Use freshly exported optical tables for training
and scoring with the mask. Previously published optical model scores used
unmasked features. The single-machine XGBoost Parquet training path requires the A6
`cloud` field so that its raster validation uses the same masking policy.
For Spark XGBoost, use one consistent generation of the optical tables for
all splits. The U-Net's whole-chip input path does not use these tabular indices.
The recorded analysis ran as a single-machine job. When regenerating the
optical development tables, use `spark_ingest.py --optical --splits train valid`
with a new output root and the matching Sentinel-2 and JRC inputs.

## B4: Otsu weak-label quality

The report compares the dataset's fixed `S1OtsuLabelHand` masks with the hand
labels on the 252 training and 89 validation chips. This is a quality check
on the Otsu label source where human labels are available. The weak-only
chips have no hand reference in this comparison. Test and Bolivia are
excluded. Reproduce the [per-event CSV](../artifacts/eda/b4_otsu_by_event.csv)
with matching `S1Hand`, `LabelHand`, `S1OtsuLabelHand`, `JRCWaterHand` and
split CSVs in the Sen1Floods11 v1.1 layout:

```bash
python -m scripts.score_otsu
cmp results/otsu_baseline/b4_otsu_by_event.csv artifacts/eda/b4_otsu_by_event.csv
```

| Split | Valid pixels | TP | FP | FN | TN | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 57,279,257 | 3,733,894 | 2,821,024 | 1,712,784 | 49,011,555 | 0.4516 | 0.5696 | 0.6855 |
| Validation | 20,274,154 | 1,597,878 | 922,532 | 633,328 | 17,120,416 | 0.5067 | 0.6340 | 0.7161 |

A pixel is scored if it has a hand label and finite values in both radar
bands, as in the existing baseline. Otsu no-data predicts dry on this common
denominator (1,887 train pixels and zero validation pixels). Event metrics
are computed by summing pixel confusion counts over chips before taking
ratios. Valid chips with no hand-labeled water still contribute false
positives and true negatives. The four all-invalid chips contribute zero
pixels, and undefined ratios are blank in the CSV. An independent pass on
the rasters verified the confusion counts and the B1 valid-pixel totals
for all 20 split/event rows.

Agreement varies substantially by event. Mekong has the highest IoU on
both splits (0.778 train, 0.823 validation). Pakistan has high recall
(0.875 train, 0.897 validation) alongside low precision (0.113 and 0.234),
indicating substantial overprediction. Somalia's validation IoU is 0.092.
The higher pooled validation value describes a different mix of chips and
water prevalence. It does not measure a training improvement or establish
the quality of all weak labels.

## Verified standalone run

The recorded runs used Spark 4.1.1 in standalone mode with source commit
`91bb5b79100e3c5edd86e7b759c311b1e327daec`. Each executor used one core and
1 GiB of heap. These are historical run settings; use the Spark configuration
available through your assigned CSU lab cluster node manager. The elapsed
times cover Spark EDA processing through CSV generation.

| Run | Chips (train / valid) | Executors / hosts | Partitions | Elapsed | Spark application | CSV parity |
|---|---:|---:|---:|---:|---|---|
| [Smoke](../artifacts/eda/spark/smoke/) | 8 / 8 | 2 / 2 | 8 | 10.1 s | `app-20261202235742-0014` | 6 tables, 6,438 rows, zero differences |
| [Full](../artifacts/eda/spark/full/) | 252 / 89 | 4 / 3 | 16 | 17.1 s | `app-20261202235809-0015` | 6 tables, 6,779 rows, zero differences |

The smoke inputs included one all-invalid chip per split and were compared
with a single-machine run of the same subset. The full inputs contained 682
GeoTIFFs and two split CSVs. All 684 source files matched their recorded
SHA-256 digests before staging, and the HDFS split files matched the committed
split hashes. The full run matched the committed reference CSVs with
`scripts/compare_eda.py` at the default tolerance. All five plots regenerated
from the Spark CSVs matched the committed PNGs byte for byte.

The [verification artifacts](../artifacts/eda/spark/) include both sets of
Spark CSVs, source and run provenance, bundle and file checksums, and the
execution logs. The logs record the exact submission commands. The full job
read `hdfs:///user/$USER/data/sen1floods11/v1.1` in the account used for that
run. The smoke job used a separate path. B1 covers all 10 development events.
Bolivia is the 11th event and remains reserved for E4.

To recheck the committed full results and regenerate the figures:

```bash
python -m scripts.compare_eda artifacts/eda artifacts/eda/spark/full
python -m scripts.plot_eda --data artifacts/eda/spark/full --out /tmp/eda_spark_figures
```

## Spark aggregation

`scripts/eda_spark.py` produces the same six CSV files with Spark, and
`scripts/compare_eda.py` checks them against the reference tables: every count
equal, every other number equal to the CSV's six significant digits.

**Why not the A5 pixel table.** That table keeps only valid pixels, so it
cannot give the no-data rate, and its `vv` and `vh` are clipped to the
training range, so its histogram tails differ from the raw dB used here. The
job therefore reads the GeoTIFFs, like A5 does, but reduces each chip on the
executor and never writes a pixel table.

**How it works.**

1. The driver reads the train and valid split files (`binaryFile`), refuses
   Bolivia and duplicate chips, and lists each chip's `S1Hand` and
   `LabelHand` GeoTIFF.
2. `binaryFile` loads the 682 GeoTIFFs; rows are repartitioned by chip and
   sorted, so a chip's two rasters meet on one executor.
3. `mapInPandas(floodmap.eda_spark.chip_batches)` decodes each chip with
   Rasterio and applies `floodmap.eda.chip_counts` and `ClassHistograms`, the
   functions of the single-machine script. It emits one B1 row per chip, one
   row per non-zero 0.1 dB bin per band and class (bins -1 and 800 hold the out-of-range
   pixels), and one moment row (n, sum, sum of squares, min, max) per band
   and class.
4. Spark adds them up: B1 per event and per split (`groupBy().sum()`), B2
   per split, band, class and bin, and the moments. The driver checks Spark's
   B1 sums against the chip rows, rebuilds the histograms with
   `floodmap.eda.histograms_from_records`, and writes the CSV files with
   `floodmap.eda.write_tables`. Thresholds are still chosen on train only.

**Tests.** `tests/test_eda_spark.py` runs the executor code on synthetic
GeoTIFFs with batch sizes that split a chip across Arrow batches, adds the
records up as Spark does, and compares the result with the single-machine
script.
In the recorded test, emulation over the real train and valid data matched all
6,779 committed rows. The last test runs the real job in Spark local mode; it is
skipped where PySpark or Java is unavailable.

### Minimum data to stage

Only what the job reads: the two split files and `S1Hand` + `LabelHand` for
the 341 train and valid chips. That is 684 files, 548 MB as one tar (about
1.6 GB in HDFS with three replicas). No test, Bolivia, Sentinel-2, JRC or
weakly labeled data. The layout is the one `spark_ingest.py` expects, so the
same HDFS root can be extended later.

Set `SEN1FLOODS11_ROOT` to the dataset root containing `v1.1/`, then pack the
minimum inputs:

```bash
scripts/cluster/pack_eda_inputs.sh "$SEN1FLOODS11_ROOT" sen1floods11_eda_inputs.tar
```

### Running through your CSU lab cluster account

`scripts/cluster/check_env.sh` is a read-only check of Java, Spark, the
Python packages (numpy, pandas, pyarrow, rasterio, pyspark) and HDFS.
`scripts/cluster/run_eda_spark.sh` runs the tests in local mode (`test`),
a 2-core job (`smoke`) or the full job (`full`), then the comparison against
the committed full-input reference. Both cluster modes read the configured
input root. The recorded 16-chip smoke test used a separate input root and
matching reference, as recorded in its log. The runner sizes executors
for one-core, 2 GB workers with one 1 GB executor per worker.
Commands are in "Deployment" below.

### Deployment

The recorded deployment used Spark 4.1.1, Java 17, Python 3.13.5, and four
one-core 2 GB workers. These are historical environment details, not
requirements or guarantees for other cluster accounts. Obtain the Spark
master URL, HDFS authority, and node-manager hostname assigned to your account
from your CSU lab cluster instructions. The commands use the recorded
allocation as an example; adjust executor settings to the resources assigned
to your job. Set
`SPARK_MASTER`, `HDFS_AUTHORITY`, `CSU_USER`, and `CSU_NODE_MANAGER` to those
values.

**1. Python environment** (use a path accessible to the driver and executors):

```bash
export SPARK_MASTER="spark://your-cluster-master:port"
export HDFS_AUTHORITY="your-hdfs-host:port"
export CSU_USER="your-csu-user"
export CSU_NODE_MANAGER="your-assigned-node-manager"
SPARK_PYTHON="$HOME/venvs/floodmap-eda/bin/python"

bash scripts/cluster/setup_venv.sh
spark-submit --master "$SPARK_MASTER" --total-executor-cores 4 --executor-cores 1 \
  --executor-memory 512m --conf "spark.pyspark.python=$SPARK_PYTHON" \
  --conf "spark.pyspark.driver.python=$SPARK_PYTHON" scripts/cluster/probe_workers.py
```

PySpark is not installed in the venv: `spark-submit` uses the cluster's own
`$SPARK_HOME/python`. The probe reads no data; it reports each executor's
host, interpreter and package versions.

**2. Code and data** (from a machine with the project checkout and dataset):

```bash
COMMIT=$(git rev-parse HEAD)
git archive --format=tar --prefix=cs435-eda/ --add-virtual-file="cs435-eda/SOURCE_COMMIT:$COMMIT" "$COMMIT" > "$TMPDIR/cs435-eda.tar"
scripts/cluster/pack_eda_inputs.sh "$SEN1FLOODS11_ROOT" "$TMPDIR/sen1floods11_eda_inputs.tar"
scp "$TMPDIR/cs435-eda.tar" "$TMPDIR/sen1floods11_eda_inputs.tar" "$CSU_USER@$CSU_NODE_MANAGER:"
```

**3. HDFS staging** (on your assigned node manager; refuses to touch an existing copy):

```bash
tar -xf cs435-eda.tar                    # the pushed commit; its id is in cs435-eda/SOURCE_COMMIT
mkdir -p eda_stage && tar -xf sen1floods11_eda_inputs.tar -C eda_stage
HDFS="hdfs://$HDFS_AUTHORITY"
DEST=$HDFS/user/$USER/data/sen1floods11
hdfs dfs -test -e $DEST/v1.1 && echo "already staged: stop and check" \
  || { hdfs dfs -mkdir -p $DEST && hdfs dfs -put eda_stage/v1.1 $DEST/; }
hdfs dfs -count $DEST/v1.1               # expect 684 files
```

**4. Run** (on your assigned node manager, in `cs435-eda/`; each mode compares with `artifacts/eda` at the end):

```bash
export EDA_INPUT_ROOT="$HDFS/user/$USER/data/sen1floods11"
scripts/cluster/run_eda_spark.sh test    # tests/test_eda_spark.py, real job in Spark local mode
scripts/cluster/run_eda_spark.sh smoke   # cluster, 2 cores
scripts/cluster/run_eda_spark.sh full    # cluster, 4 cores
```

`full` runs this command:

```bash
spark-submit --master "$SPARK_MASTER" --deploy-mode client \
  --total-executor-cores 4 --executor-cores 1 --executor-memory 1g --driver-memory 1g \
  --conf "spark.pyspark.python=$SPARK_PYTHON" \
  --conf "spark.pyspark.driver.python=$SPARK_PYTHON" \
  --conf spark.python.worker.reuse=true --py-files floodmap.zip \
  scripts/eda_spark.py --input-root "$EDA_INPUT_ROOT" \
  --out results/eda_spark_full
```

Copy `results/eda_spark_full/` and its log back and run
`python scripts/compare_eda.py artifacts/eda results/eda_spark_full` from the project checkout.
