# Reproducing the Sen1Floods11 Parquet tables

This guide recreates the hand-labeled pixel tables and weak-label tables in
HDFS using Spark jobs submitted through the node manager assigned to your CSU
lab cluster account. Generated Parquet outputs are not stored in this
repository. The `spark_ingest.py` job reads each GeoTIFF from HDFS, processes
chips on Spark executors, and writes event-partitioned Parquet.

## What the job produces

The hand-labeled tables follow the dataset's split CSVs. All hand-labeled
Bolivia chips are grouped into the held-out `bolivia` output. Weak Bolivia
chips are excluded from training.

```text
/user/$USER/data/floodmap/pixels/
├── hand/
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── bolivia/
└── weak_otsu/
```

Each split directory is partitioned by flood event (`event=Ghana/`, etc.) and
contains Parquet part files. Each row represents a labeled pixel with its chip
ID, row/column, radar features, and label. Hand-labeled rows also include
`perm_water`; weak rows do not, because the weak dataset has no JRC mask.
`weak_otsu` uses the Sentinel-1 Otsu labels. The optional `weak_s2index` output
uses the alternative Sentinel-2 water-index labels and is a separate
experiment, not additional independent rows.

## 1. Download the inputs to a staging directory

From the project directory, download the Sentinel-1 hand data and weak data
to a staging directory, without the optional hand Sentinel-2 imagery:

```bash
python scripts/download_data.py --root . --no-s2 --weak
```

The staging tree should include `./v1.1/`. The downloader skips files already
present with their expected size, so this also resumes an interrupted download.
It downloads metadata, hand labels and masks, weak Sentinel-1 imagery, and
both weak label sources. Do not use `--weak-s2`; those imagery files are not
needed for these tables.

## 2. Copy the data into HDFS

The input root expected by the Spark job is
`hdfs:///user/$USER/data/sen1floods11`, containing `v1.1/`.

If that HDFS root does not already contain the dataset:

```bash
hadoop fs -mkdir -p "/user/$USER/data/sen1floods11"
hadoop fs -put ./v1.1 "/user/$USER/data/sen1floods11/"
```

If the hand data is already there but weak data is not, upload only the weak
directory:

```bash
hadoop fs -put ./v1.1/data/flood_events/WeaklyLabeled \
  "/user/$USER/data/sen1floods11/v1.1/data/flood_events/"
```

Do not run the second `-put` if `WeaklyLabeled` already exists in HDFS; first
check what is present:

```bash
hadoop fs -ls "/user/$USER/data/sen1floods11/v1.1/data/flood_events"
hadoop fs -du -s -h "/user/$USER/data/sen1floods11/v1.1"
```

Keep the staging copy until the HDFS inputs and Parquet outputs have been
verified.

## 3. Prepare the Spark Python environment

Use the Spark installation available to your CSU lab cluster account. The
driver and YARN executors must use a Python environment containing NumPy,
pandas, PyArrow, Rasterio, and SciPy. Set `SPARK_PYTHON` to an environment
path that is accessible to the YARN executors; this example can be changed to
match your setup:

```bash
SPARK_PYTHON="$HOME/venvs/floodmap-ingest/bin/python"
export PYSPARK_DRIVER_PYTHON="$SPARK_PYTHON"
export PYSPARK_PYTHON="$SPARK_PYTHON"

"$PYSPARK_DRIVER_PYTHON" -c \
  'import numpy, pandas, pyarrow, rasterio, scipy; print("ingest dependencies available")'
```

The venv path and packages must also be available on YARN executor nodes.
A recorded cluster run used Spark 4.1.1 and Java 17; versions and resource
availability may differ between cluster accounts. Treat the executor
allocation in the commands below as an example and adjust it to your
account's scheduler limits. Package the project code for distribution to
executors:

```bash
zip -r floodmap.zip floodmap
```

This zip contains the project's `floodmap` Python package, not the satellite
data or third-party packages.

## 4. Build the hand-labeled tables

This processes all four hand-labeled splits. Do not pass `--optical`, because
the download command above skipped Sentinel-2:

```bash
spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 4 \
  --executor-cores 4 \
  --executor-memory 4G \
  --conf spark.executor.memoryOverhead=1G \
  --conf spark.pyspark.python="$HOME/venvs/floodmap-ingest/bin/python" \
  --py-files floodmap.zip \
  scripts/spark_ingest.py \
  --input-root "hdfs:///user/$USER/data/sen1floods11" \
  --out "hdfs:///user/$USER/data/floodmap/pixels/hand"
```

The job writes `train`, `valid`, `test`, and `bolivia` under the output path.
Validation is for model selection; test and Bolivia are reserved for final
evaluation.

## 5. Build the weakly labeled table

The default weak label source is Otsu. This writes
`/user/$USER/data/floodmap/pixels/weak_otsu`:

```bash
spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 4 \
  --executor-cores 4 \
  --executor-memory 4G \
  --conf spark.executor.memoryOverhead=1G \
  --conf spark.pyspark.python="$HOME/venvs/floodmap-ingest/bin/python" \
  --py-files floodmap.zip \
  scripts/spark_ingest.py \
  --input-root "hdfs:///user/$USER/data/sen1floods11" \
  --out "hdfs:///user/$USER/data/floodmap/pixels" \
  --splits weak \
  --weak-labels otsu
```

To build the alternative S2-index label table as well, repeat the command
with `--weak-labels s2index`. It writes a separate `weak_s2index` directory.
The weak outputs exclude the Bolivia event to prevent training on the
held-out flood.

The writer does not overwrite existing output by default. If a failed run
already created the target directory, inspect it first; pass `--overwrite`
only when you intend to replace that output.

## 6. Verify and record the results

Each completed split should have an `_SUCCESS` marker and event directories
containing `.parquet` part files. The job prints row count, water share,
elapsed time, and destination for each output. Record those counts and the
runtime in the project results; do not infer row counts from file sizes.

Check the output sizes, excluding any smoke-test directory by naming only the
completed table paths:

```bash
hadoop fs -du -s -h \
  "/user/$USER/data/floodmap/pixels/hand" \
  "/user/$USER/data/floodmap/pixels/weak_otsu"

hadoop fs -ls "/user/$USER/data/floodmap/pixels/hand/train"
hadoop fs -ls "/user/$USER/data/floodmap/pixels/weak_otsu"
```

One completed run reported 4.1 GB logical / 12.4 GB including HDFS replicas
for `hand`, and 43.9 GB logical / 131.8 GB with replicas for `weak_otsu`.
These are reference measurements; compression, Spark output partitioning, and
dataset contents can change the sizes. Together the tables were about 48.0 GB
logical and 144.2 GB including replicas.

## Reproduction notes

- The complete end-to-end run took about 1.5 hours, including download,
  transfer to HDFS, and Spark processing. Network and cluster load affect this.
- Keep the generated Parquet in HDFS for reuse rather than committing it to
  Git. This project documents the commands and schema; it does not bundle the
  dataset or the Parquet outputs.
- `scripts/spark_ingest.py` defaults to the four hand splits. Weak data is
  opt-in with `--splits weak`.
- To train the distributed XGBoost models on these tables and reproduce the
  baseline, tuning, and weak-label sensitivity results, see
  [XGBOOST_EXPERIMENTS.md](./XGBOOST_EXPERIMENTS.md).
