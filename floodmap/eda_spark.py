"""Executor side of the Spark EDA job (scripts/eda_spark.py), without importing Spark.

Each chip's two GeoTIFFs (S1Hand, LabelHand) arrive as bytes. They are decoded
and reduced with the same floodmap.eda functions as the local script, then sent
back as long-format records that Spark adds up with group-by sums:

    record = "chip"     one row per chip: the B1 counts of floodmap.eda.chip_counts
    record = "bin"      one row per non-zero histogram bin of a band and class
    record = "moment"   one row per band and class: n, sum, sum of squares, min, max

No pixel leaves the executor, so the job never builds a pixel table.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from floodmap.eda import COUNT_FIELDS, ClassHistograms, chip_counts, histogram_records, moment_records

KINDS = ("label", "s1")
# Column name and Spark SQL type of every record column; unused columns are null.
RECORD_SCHEMA = (
    ("record", "string"), ("split", "string"), ("chip_id", "string"), ("event", "string"),
    *((name, "bigint") for name in COUNT_FIELDS),
    ("band", "string"), ("class", "string"), ("bin", "int"), ("bin_pixels", "bigint"),
    ("n", "bigint"), ("total", "double"), ("total_sq", "double"), ("lo", "double"), ("hi", "double"),
)
RECORD_COLUMNS = tuple(name for name, _ in RECORD_SCHEMA)
_STRING_COLUMNS = tuple(name for name, kind in RECORD_SCHEMA if kind == "string")
_INTEGER_COLUMNS = (*COUNT_FIELDS, "bin", "bin_pixels", "n")


def spark_schema_ddl() -> str:
    """The record schema as a Spark DDL string, for mapInPandas."""
    return ", ".join(f"`{name}` {kind}" for name, kind in RECORD_SCHEMA)


def decode(content: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile

    with MemoryFile(bytes(content)) as memory_file, memory_file.open() as dataset:
        return dataset.read()


def chip_frame(split: str, chip_id: str, label: np.ndarray, s1: np.ndarray) -> pd.DataFrame:
    """All records of one chip. label (H, W) int8, s1 (2, H, W) float32, as floodmap.data.ChipReader returns them."""
    counts = chip_counts(chip_id, label, s1)
    histograms = ClassHistograms()
    histograms.add_chip(label, s1)
    key = {"split": split, "chip_id": chip_id, "event": counts["event"]}
    rows = [{"record": "chip", **key, **{name: counts[name] for name in COUNT_FIELDS}}]
    rows += [{"record": "bin", **key, "band": r["band"], "class": r["class"], "bin": r["bin"], "bin_pixels": r["pixels"]}
             for r in histogram_records(histograms)]
    rows += [{"record": "moment", **key, **r} for r in moment_records(histograms)]
    frame = pd.DataFrame(rows, columns=list(RECORD_COLUMNS))
    # For an all-invalid chip, band and class are entirely null. Pandas infers
    # float columns, which PyArrow can convert to ChunkedArrays when Spark expects strings.
    for name in _STRING_COLUMNS:
        frame[name] = frame[name].astype(object)
    for name in _INTEGER_COLUMNS:
        frame[name] = frame[name].astype("Int64")
    return frame


def chip_batches(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """mapInPandas body. Input rows (split, chip_id, kind, content), sorted by chip_id within the partition."""

    def reduce(split: str, chip_id: str, rasters: dict[str, bytes]) -> pd.DataFrame:
        missing = set(KINDS) - rasters.keys()
        if missing:
            raise ValueError(f"{chip_id} is missing raster(s): {', '.join(sorted(missing))}")
        # Same casts as floodmap.data.ChipReader.
        s1 = decode(rasters["s1"]).astype(np.float32)
        label = decode(rasters["label"])[0].astype(np.int8)
        if s1.shape[0] != 2:
            raise ValueError(f"{chip_id}: expected 2 radar bands, got {s1.shape[0]}")
        return chip_frame(split, chip_id, label, s1)

    current, split, rasters = None, None, {}
    for batch in batches:
        for row in batch.itertuples(index=False):
            if row.chip_id != current:
                if current is not None:
                    yield reduce(split, current, rasters)
                current, split, rasters = row.chip_id, row.split, {}
            if row.kind in rasters:
                raise ValueError(f"duplicate {row.kind} raster for {row.chip_id}")
            rasters[row.kind] = row.content
    if current is not None:
        yield reduce(split, current, rasters)
