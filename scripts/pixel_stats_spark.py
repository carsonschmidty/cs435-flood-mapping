"""Counts and feature means of the Spark pixel table, for the A8 check. Read-only.

    spark-submit --py-files floodmap.zip scripts/pixel_stats_spark.py \
        --pixels hdfs:///user/$USER/data/floodmap/pixels/hand \
        --norm-stats artifacts/norm_stats.json --ingest-commit <commit spark_ingest.py ran from> \
        --out spark_pixel_stats.json

Reads <pixels>/train and <pixels>/valid as written by scripts/spark_ingest.py,
writes nothing to HDFS, and writes one JSON file on the driver in the same
format as scripts/pixel_stats_local.py. It also checks the table's schema and
looks for duplicate pixels, missing keys and labels other than 0 and 1.
Pass the normalization file the ingest job used, so its hash can be compared.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from floodmap.columns import LABEL_COLUMN, OPTICAL_FEATURES, PERMANENT_COLUMN
from floodmap.data import SPLIT_DIR
from floodmap.pixel_stats import FEATURES, artifact, check_schema, chip_record, save


def split_records(spark, path: str):
    """Per-chip records, table checks and column names of one split directory."""
    from pyspark.sql import functions as F

    table = spark.read.parquet(path)
    schema_problems = check_schema({field.name: field.dataType.simpleString() for field in table.schema.fields})
    for problem in schema_problems:
        print(f"{path}: {problem}", file=sys.stderr)

    def bad(name):
        return F.isnull(name) | F.isnan(name)

    per_chip = table.groupBy("chip_id", "event").agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum((F.col(LABEL_COLUMN) == 1).cast("long")).alias("water"),
        F.sum(F.col(PERMANENT_COLUMN).cast("long")).alias("perm_water"),
        *[F.sum(F.when(~bad(name), F.col(name).cast("double"))).alias(f"sum_{name}") for name in FEATURES],
        *[F.sum(bad(name).cast("long")).alias(f"nonfinite_{name}") for name in FEATURES],
    ).collect()
    records = [
        chip_record(row["chip_id"], row["event"], row["rows"], row["water"] or 0, row["perm_water"] or 0,
                    {name: row[f"sum_{name}"] or 0.0 for name in FEATURES},
                    {name: row[f"nonfinite_{name}"] or 0 for name in FEATURES})
        for row in per_chip
    ]
    checks = {
        "schema_problems": len(schema_problems),
        "duplicate_pixels": table.groupBy("chip_id", "row", "col").count().where(F.col("count") > 1).count(),
        "null_keys": table.where(F.isnull("chip_id") | F.isnull("event") | F.isnull("row") | F.isnull("col")).count(),
        "bad_labels": table.where(~F.col(LABEL_COLUMN).isin(0, 1) | F.isnull(LABEL_COLUMN)).count(),
    }
    return records, checks, set(table.columns)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pixels", required=True, help="directory holding the train/ and valid/ Parquet tables")
    parser.add_argument("--splits", nargs="+", choices=("train", "valid"), default=["train", "valid"])
    parser.add_argument("--norm-stats", type=Path, help="the normalization file the ingest job used")
    parser.add_argument("--ingest-commit", help="git commit spark_ingest.py was run from")
    parser.add_argument("--out", type=Path, required=True, help="output JSON on the driver")
    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("floodmap-pixel-stats").getOrCreate()
    try:
        records, columns = {}, set()
        checks = {"schema_problems": 0, "duplicate_pixels": 0, "null_keys": 0, "bad_labels": 0}
        for split in args.splits:
            records[split], split_checks, split_columns = split_records(spark, f"{args.pixels.rstrip('/')}/{split}")
            columns |= split_columns
            checks = {name: checks[name] + split_checks[name] for name in checks}
            print(f"{split}: {sum(r['rows'] for r in records[split]):,} rows, checks {split_checks}", flush=True)
        provenance = {
            "pixels": args.pixels,
            "ingest_commit": args.ingest_commit,
            "norm_stats_sha256": hashlib.sha256(args.norm_stats.read_bytes()).hexdigest() if args.norm_stats else None,
            "dataset_version": SPLIT_DIR.split("/", 1)[0],
            "optical": bool(columns & set(OPTICAL_FEATURES)),
            "spark_version": spark.version,
            "command": " ".join(["spark-submit", "scripts/pixel_stats_spark.py", *sys.argv[1:]]),
        }
    finally:
        spark.stop()
    save(artifact("spark-parquet", records, provenance, checks), args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
