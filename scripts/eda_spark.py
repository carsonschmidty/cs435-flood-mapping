"""Roadmap B1 and B2 with Spark: the same CSV files as scripts/eda_counts.py, aggregated on a cluster.

    zip -r floodmap.zip floodmap
    spark-submit --py-files floodmap.zip scripts/eda_spark.py \
        --input-root hdfs:///user/$USER/data/sen1floods11 --out results/eda_spark
    python scripts/compare_eda.py artifacts/eda results/eda_spark

Reads only S1Hand and LabelHand of the train and valid chips, plus the two
split files, with Spark's binaryFile source. Each chip is decoded and reduced
on an executor by floodmap.eda_spark (B1 counts, 0.1 dB histogram bins and
moments, the floodmap.eda definitions). Spark then adds them up: B1 per event
and split, B2 per split, band, class and bin. No pixel table is written. The
driver writes the CSV files with floodmap.eda.write_tables, so the formats,
thresholds and rounding are those of the local run.

The test split and the held-out Bolivia event are refused: they must not shape
modelling decisions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # spark-submit runs this file directly; make `floodmap` and `scripts` importable

from floodmap.data import HELD_OUT_EVENT, SPLIT_DIR, SPLIT_FILES, chip_event  # noqa: E402
from floodmap.eda import (  # noqa: E402
    COUNT_FIELDS, HIST_HI, HIST_LO, HIST_STEP, PRIMARY_SPLIT, histograms_from_records, total_counts, write_tables,
)
from floodmap.eda_spark import chip_batches, spark_schema_ddl  # noqa: E402

ALLOWED_SPLITS = ("train", "valid")
RASTERS = {"s1": ("S1Hand", "_S1Hand.tif"), "label": ("LabelHand", "_LabelHand.tif")}
HAND_DIR = "v1.1/data/flood_events/HandLabeled"


def parse_split_file(content: bytes) -> list[str]:
    """Chip ids of a split file, in file order, parsed like floodmap.data.split_chips."""
    rows = csv.reader(io.StringIO(content.decode("utf-8")))
    return [row[0].replace("_S1Hand.tif", "") for row in rows if row]


def check_chips(chips: dict[str, list[str]]) -> None:
    """Refuse held-out chips and chips listed twice, within or across splits."""
    seen: dict[str, str] = {}
    for split, ids in chips.items():
        for chip in ids:
            if chip_event(chip) == HELD_OUT_EVENT:
                raise ValueError(f"{split} lists {chip} from the held-out event {HELD_OUT_EVENT}")
            if chip in seen:
                raise ValueError(f"{chip} is listed in {seen[chip]} and again in {split}")
            seen[chip] = split


def raster_paths(root: str, chips: dict[str, list[str]]) -> list[tuple[str, str, str, str]]:
    """(path, split, chip_id, kind) of every GeoTIFF the job reads."""
    return [(f"{root}/{HAND_DIR}/{folder}/{chip}{suffix}", split, chip, kind)
            for split, ids in chips.items() for chip in ids for kind, (folder, suffix) in RASTERS.items()]


def git_commit() -> str | None:
    """The checkout's commit, or the SOURCE_COMMIT file a `git archive` deployment writes next to it."""
    marker = REPO / "SOURCE_COMMIT"
    if marker.is_file():
        return marker.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", required=True, help="folder holding v1.1/ (hdfs://, file:// or a local path)")
    parser.add_argument("--out", type=Path, required=True, help="local folder for the CSV files (on the driver)")
    parser.add_argument("--splits", nargs="+", choices=ALLOWED_SPLITS, default=list(ALLOWED_SPLITS))
    parser.add_argument("--partitions", type=int, help="chip partitions (default: 4 x Spark's default parallelism)")
    args = parser.parse_args()
    if PRIMARY_SPLIT not in args.splits:
        parser.error(f"--splits must include {PRIMARY_SPLIT}: it picks the reference thresholds")
    if args.partitions is not None and args.partitions < 1:
        parser.error("--partitions must be positive")

    from pyspark import StorageLevel
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = SparkSession.builder.appName("floodmap-eda-b1-b2").getOrCreate()
    # A few chips per Arrow batch keeps an executor's Python worker at a few MB.
    spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "4")
    started = time.monotonic()
    try:
        root = args.input_root.rstrip("/")
        split_paths = {s: f"{root}/{SPLIT_DIR}/{SPLIT_FILES[s]}" for s in args.splits}
        split_bytes = {Path(r.path).name: bytes(r.content) for r in
                       spark.read.format("binaryFile").load(list(split_paths.values())).select("path", "content").collect()}
        missing = [p for p in split_paths.values() if Path(p).name not in split_bytes]
        if missing:
            raise FileNotFoundError(f"split file(s) not found: {', '.join(missing)}")
        chips = {s: parse_split_file(split_bytes[Path(p).name]) for s, p in split_paths.items()}
        check_chips(chips)

        manifest_rows = raster_paths(root, chips)
        files = (spark.read.format("binaryFile").load([path for path, *_ in manifest_rows])
                 .select(F.col("path"), "content"))
        # binaryFile reports fully qualified paths; match on the part after the input root.
        manifest = spark.createDataFrame([(f"{HAND_DIR}/{p.split(f'/{HAND_DIR}/', 1)[1]}", s, c, k)
                                          for p, s, c, k in manifest_rows], "relative string, split string, chip_id string, kind string")
        files = files.withColumn("relative", F.regexp_extract("path", rf"({HAND_DIR}/.*)$", 1))
        inputs = files.join(F.broadcast(manifest), "relative", "inner")
        found = inputs.count()
        if found != len(manifest_rows):
            raise FileNotFoundError(f"found {found} of {len(manifest_rows)} GeoTIFFs under {root}/{HAND_DIR}")

        partitions = args.partitions or 4 * spark.sparkContext.defaultParallelism
        records = (inputs.select("split", "chip_id", "kind", "content")
                   .repartition(partitions, "chip_id")
                   .sortWithinPartitions("chip_id", "kind")
                   .mapInPandas(chip_batches, schema=spark_schema_ddl())
                   .persist(StorageLevel.MEMORY_AND_DISK))

        # B1: per-chip rows come back for b1_chips.csv; Spark sums them per event and per split.
        chip_rows = [r.asDict() for r in records.where("record = 'chip'").select("split", "chip_id", "event", *COUNT_FIELDS).collect()]
        sums = [F.sum(name).alias(name) for name in COUNT_FIELDS]
        spark_events = {(r["split"], r["event"]): r.asDict() for r in
                        records.where("record = 'chip'").groupBy("split", "event").agg(F.count("*").alias("chips"), *sums).collect()}
        spark_splits = {r["split"]: r.asDict() for r in
                        records.where("record = 'chip'").groupBy("split").agg(F.count("*").alias("chips"), *sums).collect()}
        # B2: histogram bins and moments summed over every chip of a split.
        bins = records.where("record = 'bin'").groupBy("split", "band", "class", "bin").agg(F.sum("bin_pixels").alias("pixels")).collect()
        moments = (records.where("record = 'moment'").groupBy("split", "band", "class")
                   .agg(F.sum("n").alias("n"), F.sum("total").alias("total"), F.sum("total_sq").alias("total_sq"),
                        F.min("lo").alias("lo"), F.max("hi").alias("hi")).collect())

        executors = spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size() - 1
        spark_info = {"version": spark.version, "master": spark.sparkContext.master, "executors_seen": executors,
                      "default_parallelism": spark.sparkContext.defaultParallelism, "partitions": partitions,
                      "app_id": spark.sparkContext.applicationId}
    finally:
        spark.stop()

    # Chip rows in split-file order, as the local script writes them.
    by_id = {(r["split"], r["chip_id"]): r for r in chip_rows}
    if len(by_id) != len(chip_rows) or set(by_id) != {(s, c) for s, ids in chips.items() for c in ids}:
        raise RuntimeError("the job did not return exactly one B1 record per listed chip")
    ordered = {s: [{k: by_id[s, c][k] for k in ("chip_id", "event", *COUNT_FIELDS)} for c in ids] for s, ids in chips.items()}
    # Spark's sums per event and split must equal the same sums done here from the chip rows.
    for split, rows in ordered.items():
        expected = {"split": {split: total_counts(rows)},
                    "event": {e: total_counts(r for r in rows if r["event"] == e) for e in {r["event"] for r in rows}}}
        got = {"split": {split: spark_splits[split]}, "event": {e: v for (s, e), v in spark_events.items() if s == split}}
        for level in ("split", "event"):
            for key, mine in expected[level].items():
                theirs = got[level].get(key)
                if theirs is None or any(int(theirs[f]) != mine[f] for f in ("chips", *COUNT_FIELDS)):
                    raise RuntimeError(f"Spark {level} totals for {split}/{key} disagree with the chip rows")
    histograms = {s: histograms_from_records([r.asDict() for r in bins if r["split"] == s],
                                             [r.asDict() for r in moments if r["split"] == s]) for s in chips}
    write_tables(args.out, ordered, histograms)

    provenance = {
        "roadmap_steps": ["B1", "B2"],
        "engine": "spark",
        "source_commit": git_commit(),
        "input_root": root,
        "inputs": "HandLabeled/S1Hand and HandLabeled/LabelHand GeoTIFFs and the split files, read with binaryFile",
        "geotiffs_read": len(manifest_rows),
        "split_files_sha256": {s: hashlib.sha256(split_bytes[Path(p).name]).hexdigest() for s, p in split_paths.items()},
        "splits": list(chips),
        "chips": {s: len(ids) for s, ids in chips.items()},
        "excluded": "test split and the held-out Bolivia event",
        "sampling": "none: every pixel of every chip in the splits",
        "validity_rule": "floodmap.data.valid_mask: label != -1 and both radar bands finite",
        "b2_histogram": {"lo_db": HIST_LO, "hi_db": HIST_HI, "step_db": HIST_STEP},
        "spark": spark_info,
        "command": " ".join(["spark-submit", "scripts/eda_spark.py", *sys.argv[1:]]),
        "python": platform.python_version(),
        "seconds": round(time.monotonic() - started, 1),
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    for split, rows in ordered.items():
        t = total_counts(rows)
        print(f"{split}: {t['chips']} chips, {t['pixels']:,} pixels, {t['valid']:,} valid, water {t['water']:,}, "
              f"no data {t['invalid']:,}", flush=True)
    print(f"wrote {args.out} in {provenance['seconds']}s on {executors} executor(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
