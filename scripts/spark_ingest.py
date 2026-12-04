"""Build Sen1Floods11 pixel tables from GeoTIFFs stored in HDFS.

    spark-submit --py-files floodmap.zip scripts/spark_ingest.py \
        --input-root hdfs:///user/$USER/data/sen1floods11 \
        --out hdfs:///user/$USER/data/floodmap/pixels/hand

Hand outputs are train, valid, test and bolivia. Use --splits weak to build a
separate weakly labeled table, choosing its label raster with --weak-labels.
For full-chip Bolivia inference, use --splits bolivia --include-unlabeled;
this retains radar-valid pixels whose hand label is -1.
Outputs are partitioned by event. HDFS reads are distributed with Spark's
binaryFile source; Rasterio decodes each chip on an executor.
"""

from __future__ import annotations

import argparse
import posixpath
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

HAND_SPLITS = ("train", "valid", "test", "bolivia")
SPLITS = (*HAND_SPLITS, "weak")
HAND_FILES = {
    "s1": ("S1Hand", "_S1Hand.tif"),
    "label": ("LabelHand", "_LabelHand.tif"),
    "jrc": ("JRCWaterHand", "_JRCWaterHand.tif"),
    "s2": ("S2Hand", "_S2Hand.tif"),
}
WEAK_LABEL_FILES = {
    "otsu": ("S1OtsuLabelWeak", "_S1OtsuLabelWeak.tif"),
    "s2index": ("S2IndexLabelWeak", "_S2IndexLabelWeak.tif"),
}
WEAK_S1_DIR = "S1Weak"
WEAK_S1_SUFFIX = "_S1Weak.tif"


def assign_splits(split_ids: dict[str, list[str]], held_out_event: str) -> dict[str, list[str]]:
    """Keep the dataset splits, moving every held-out-event chip to its own split."""
    missing = set(HAND_SPLITS) - split_ids.keys()
    if missing:
        raise ValueError(f"missing split lists: {', '.join(sorted(missing))}")

    assigned: dict[str, str] = {}
    source_splits: dict[str, str] = {}
    for split in HAND_SPLITS:
        for chip_id in split_ids[split]:
            event = chip_id.split("_", 1)[0]
            if split == "bolivia" and event != held_out_event:
                raise ValueError(f"{split} CSV contains {chip_id}, which is not in {held_out_event}")
            destination = "bolivia" if event == held_out_event else split
            previous_source = source_splits.get(chip_id)
            if previous_source is not None:
                if event == held_out_event and split == "bolivia" and previous_source != "bolivia":
                    continue
                raise ValueError(f"{chip_id} appears in multiple split CSVs")
            source_splits[chip_id] = split
            assigned[chip_id] = destination

    result = {split: [] for split in HAND_SPLITS}
    for chip_id, split in assigned.items():
        result[split].append(chip_id)
    return {split: sorted(chips) for split, chips in result.items()}


def parse_weak_chip_id(path: str) -> str | None:
    """Extract a weak chip ID from an S1Weak GeoTIFF filename."""
    name = posixpath.basename(path)
    if not name.endswith(WEAK_S1_SUFFIX):
        return None
    return name[: -len(WEAK_S1_SUFFIX)]


def exclude_held_out_event(chip_ids: Iterable[str], held_out_event: str) -> list[str]:
    """Return unique, sorted weak chip IDs outside the held-out event."""
    return sorted({chip_id for chip_id in chip_ids if chip_id.split("_", 1)[0] != held_out_event})


def _read_split_ids(spark, input_root: str, split_dir: str, split_files: dict[str, str]) -> dict[str, list[str]]:
    from pyspark.sql import functions as F

    result = {}
    for split, filename in split_files.items():
        path = f"{input_root.rstrip('/')}/{split_dir}/{filename}"
        values = (
            spark.read.option("header", "false")
            .csv(path)
            .select(F.col("_c0").cast("string").alias("filename"))
            .where(F.col("filename").isNotNull())
            .collect()
        )
        suffix = "_S1Hand.tif"
        chip_ids = []
        for row in values:
            name = posixpath.basename(row["filename"].strip())
            if not name.endswith(suffix):
                raise ValueError(f"unexpected chip entry in {path}: {row['filename']!r}")
            chip_ids.append(name[: -len(suffix)])
        result[split] = chip_ids
    return result


def _qualify_path(spark, path: str) -> str:
    jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
    filesystem = jpath.getFileSystem(spark._jsc.hadoopConfiguration())
    return str(filesystem.makeQualified(jpath))


def _assert_files_exist(spark, paths: Iterable[str]) -> None:
    expected: dict[str, set[str]] = {}
    for path in paths:
        expected.setdefault(posixpath.dirname(path), set()).add(posixpath.basename(path))

    missing = []
    for directory, basenames in expected.items():
        jpath = spark._jvm.org.apache.hadoop.fs.Path(directory)
        filesystem = jpath.getFileSystem(spark._jsc.hadoopConfiguration())
        if not filesystem.exists(jpath):
            missing.extend(f"{directory}/{name}" for name in sorted(basenames)[: 10 - len(missing)])
        else:
            found = {
                str(status.getPath().getName())
                for status in filesystem.listStatus(jpath)
                if status.isFile()
            }
            missing.extend(f"{directory}/{name}" for name in sorted(basenames - found)[: 10 - len(missing)])
        if len(missing) >= 10:
            break
    if missing:
        raise FileNotFoundError(f"missing HDFS GeoTIFF input(s): {', '.join(missing)}")


def _list_weak_chips(spark, input_root: str, held_out_event: str) -> list[str]:
    directory = (
        f"{input_root.rstrip('/')}/v1.1/data/flood_events/WeaklyLabeled/{WEAK_S1_DIR}"
    )
    jpath = spark._jvm.org.apache.hadoop.fs.Path(directory)
    filesystem = jpath.getFileSystem(spark._jsc.hadoopConfiguration())
    if not filesystem.exists(jpath):
        raise FileNotFoundError(f"weak Sentinel-1 directory not found in HDFS: {directory}")
    chip_ids = []
    for status in filesystem.listStatus(jpath):
        if status.isFile():
            chip_id = parse_weak_chip_id(str(status.getPath().getName()))
            if chip_id is not None:
                chip_ids.append(chip_id)
    return exclude_held_out_event(chip_ids, held_out_event)


def _read_chip_batches(
    batches: Iterator,
    stats,
    optical: bool,
    weak: bool,
    include_unlabeled: bool = False,
) -> Iterator:
    import numpy as np
    import pandas as pd
    from rasterio.io import MemoryFile

    from floodmap.columns import CLOUD_COLUMN, LABEL_COLUMN, PERMANENT_COLUMN, feature_names
    from floodmap.data import valid_mask
    from floodmap.features import cloud_mask, pixel_features

    names = feature_names(optical)

    def decode(content: bytes) -> np.ndarray:
        with MemoryFile(bytes(content)) as memory_file:
            with memory_file.open() as dataset:
                return dataset.read()

    def make_rows(chip_id: str, event: str, rasters: dict[str, bytes]):
        required = {"s1", "label"} | (set() if weak else {"jrc"}) | ({"s2"} if optical else set())
        missing = required - rasters.keys()
        if missing:
            raise ValueError(f"{chip_id} is missing raster(s): {', '.join(sorted(missing))}")

        s1 = decode(rasters["s1"]).astype(np.float32)
        label = decode(rasters["label"])[0].astype(np.int8)
        permanent = None if weak else decode(rasters["jrc"])[0] == 1
        s2 = decode(rasters["s2"]).astype(np.float32) if optical else None
        if s1.shape[0] != 2 or label.shape != s1.shape[1:]:
            raise ValueError(f"inconsistent raster shapes for {chip_id}")
        if permanent is not None and permanent.shape != label.shape:
            raise ValueError(f"inconsistent JRC raster shape for {chip_id}")
        if s2 is not None and (s2.shape[0] != 13 or s2.shape[1:] != label.shape):
            raise ValueError(f"inconsistent Sentinel-2 raster shape for {chip_id}")

        radar_valid = np.isfinite(s1).all(axis=0)
        valid = radar_valid if include_unlabeled else valid_mask(label, s1)
        rows, cols = np.nonzero(valid)
        if not rows.size:
            return None

        cloud = cloud_mask(s2) if s2 is not None else None
        features = pixel_features(s1, stats, s2, cloud=cloud)
        output = {
            "chip_id": np.full(rows.size, chip_id, dtype=object),
            "event": np.full(rows.size, event, dtype=object),
            "row": rows.astype(np.int16),
            "col": cols.astype(np.int16),
        }
        output.update({name: features[index, rows, cols] for index, name in enumerate(names)})
        output[LABEL_COLUMN] = label[rows, cols]
        if cloud is not None:
            output[CLOUD_COLUMN] = cloud[rows, cols]
        if permanent is not None:
            output[PERMANENT_COLUMN] = permanent[rows, cols]
        return pd.DataFrame(output)

    current_chip = None
    current_event = None
    current_rasters: dict[str, bytes] = {}
    for batch in batches:
        for row in batch.itertuples(index=False):
            if row.chip_id != current_chip:
                if current_chip is not None:
                    result = make_rows(current_chip, current_event, current_rasters)
                    if result is not None:
                        yield result
                current_chip, current_event, current_rasters = row.chip_id, row.event, {}
            if row.kind in current_rasters:
                raise ValueError(f"duplicate {row.kind} raster for {row.chip_id}")
            current_rasters[row.kind] = row.content

    if current_chip is not None:
        result = make_rows(current_chip, current_event, current_rasters)
        if result is not None:
            yield result


def _output_schema(optical: bool, weak: bool):
    from pyspark.sql.types import (
        BooleanType,
        ByteType,
        FloatType,
        ShortType,
        StringType,
        StructField,
        StructType,
    )

    from floodmap.columns import CLOUD_COLUMN, LABEL_COLUMN, PERMANENT_COLUMN, feature_names

    fields = [
        StructField("chip_id", StringType(), False),
        StructField("event", StringType(), False),
        StructField("row", ShortType(), False),
        StructField("col", ShortType(), False),
    ]
    fields.extend(StructField(name, FloatType(), True) for name in feature_names(optical))
    fields.append(StructField(LABEL_COLUMN, ByteType(), False))
    if optical:
        fields.append(StructField(CLOUD_COLUMN, BooleanType(), False))
    if not weak:
        fields.append(StructField(PERMANENT_COLUMN, BooleanType(), False))
    return StructType(fields)


def _build_file_manifest(
    spark,
    chips: Iterable[tuple[str, str]],
    input_root: str,
    optical: bool,
    weak_labels: str | None = None,
):
    from pyspark.sql.types import StringType, StructField, StructType

    rows = []
    for chip_id, split in chips:
        event = chip_id.split("_", 1)[0]
        if weak_labels is None:
            file_kinds = ("s1", "label", "jrc", "s2") if optical else ("s1", "label", "jrc")
            files = [(kind, "HandLabeled", *HAND_FILES[kind]) for kind in file_kinds]
        else:
            label_directory, label_suffix = WEAK_LABEL_FILES[weak_labels]
            files = [
                ("s1", "WeaklyLabeled", WEAK_S1_DIR, WEAK_S1_SUFFIX),
                ("label", "WeaklyLabeled", label_directory, label_suffix),
            ]
        for kind, family, directory, suffix in files:
            relative = f"v1.1/data/flood_events/{family}/{directory}/{chip_id}{suffix}"
            path = _qualify_path(spark, f"{input_root.rstrip('/')}/{relative}")
            rows.append((path, chip_id, event, split, kind))

    schema = StructType(
        [
            StructField("path", StringType(), False),
            StructField("chip_id", StringType(), False),
            StructField("event", StringType(), False),
            StructField("split", StringType(), False),
            StructField("kind", StringType(), False),
        ]
    )
    return spark.createDataFrame(rows, schema), [row[0] for row in rows]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", required=True, help="HDFS path containing the v1.1/ dataset directory")
    parser.add_argument("--out", required=True, help="HDFS base path for the split-specific Parquet directories")
    parser.add_argument("--stats", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "norm_stats.json")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(HAND_SPLITS))
    parser.add_argument("--optical", action="store_true", help="include NDWI and MNDWI (requires S2Hand rasters)")
    parser.add_argument(
        "--weak-labels",
        choices=tuple(WEAK_LABEL_FILES),
        default="otsu",
        help="automatic labels to use when --splits includes weak (default: otsu)",
    )
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        help="keep every radar-valid Bolivia pixel, including label=-1 (Bolivia split only)",
    )
    parser.add_argument("--partitions", type=int, help="number of chip-processing partitions (default: Spark parallelism)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing split output directories")
    return parser.parse_args()


def main() -> None:
    from functools import partial

    from pyspark.sql import SparkSession, functions as F

    from floodmap.data import HELD_OUT_EVENT, SPLIT_DIR, SPLIT_FILES
    from floodmap.normalize import NormStats

    args = _parse_args()
    if args.partitions is not None and args.partitions < 1:
        raise ValueError("--partitions must be positive")
    if len(set(args.splits)) != len(args.splits):
        raise ValueError("--splits must not contain duplicates")
    if not args.stats.is_file():
        raise FileNotFoundError(f"normalization statistics not found: {args.stats}")

    if "weak" in args.splits and args.optical:
        raise ValueError("--optical is not supported for weak chips")
    if args.include_unlabeled and args.splits != ["bolivia"]:
        raise ValueError("--include-unlabeled is only supported with --splits bolivia")

    spark = SparkSession.builder.appName("floodmap-pixel-ingest").getOrCreate()
    spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "4")
    try:
        input_root = _qualify_path(spark, args.input_root)
        output_root = _qualify_path(spark, args.out).rstrip("/")
        if not input_root.startswith("hdfs://") or not output_root.startswith("hdfs://"):
            raise ValueError("--input-root and --out must resolve to HDFS paths")
        stats = NormStats.load(args.stats)
        selected = {}
        hand_splits = [split for split in args.splits if split in HAND_SPLITS]
        if hand_splits:
            split_ids = _read_split_ids(spark, input_root, SPLIT_DIR, SPLIT_FILES)
            assigned = assign_splits(split_ids, HELD_OUT_EVENT)
            selected.update({split: assigned[split] for split in hand_splits})
        if "weak" in args.splits:
            selected["weak"] = _list_weak_chips(spark, input_root, HELD_OUT_EVENT)
        if not any(selected.values()):
            raise ValueError("the selected splits contain no chips")

        mode = "overwrite" if args.overwrite else "error"
        for split in args.splits:
            weak = split == "weak"
            chips = [(chip_id, split) for chip_id in selected[split]]
            if not chips:
                print(f"{split}: no chips, skipped", flush=True)
                continue

            started = time.monotonic()
            weak_labels = args.weak_labels if weak else None
            file_manifest, input_paths = _build_file_manifest(
                spark, chips, input_root, args.optical, weak_labels
            )
            _assert_files_exist(spark, input_paths)
            binary_files = spark.read.format("binaryFile").load(input_paths).select("path", "content")
            input_rows = binary_files.join(F.broadcast(file_manifest), "path", "inner")

            partitions = args.partitions or min(len(chips), max(1, spark.sparkContext.defaultParallelism))
            ordered = (
                input_rows.select("chip_id", "event", "kind", "content")
                .repartition(partitions, "chip_id")
                .sortWithinPartitions("chip_id", "kind")
            )
            pixel_rows = ordered.mapInPandas(
                partial(
                    _read_chip_batches,
                    stats=stats,
                    optical=args.optical,
                    weak=weak,
                    include_unlabeled=args.include_unlabeled,
                ),
                schema=_output_schema(args.optical, weak),
            )
            output_name = f"weak_{weak_labels}" if weak else split
            target = f"{output_root}/{output_name}"
            pixel_rows.write.mode(mode).partitionBy("event").parquet(target)
            saved = spark.read.parquet(target)
            summary = saved.agg(
                F.count("*").alias("rows"),
                F.sum(F.when(F.col("label") == 1, 1).otherwise(0)).alias("water"),
            ).first()
            water_share = summary["water"] / summary["rows"] if summary["rows"] else float("nan")
            elapsed = time.monotonic() - started
            print(
                f"{split}: {summary['rows']:,} rows, water {water_share:.1%}, "
                f"{elapsed:.1f}s -> {target}",
                flush=True,
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
