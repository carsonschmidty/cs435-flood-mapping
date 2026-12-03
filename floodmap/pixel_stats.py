"""Counts and feature means of a pixel table, for checking the Spark table (roadmap A8).

Both sides reduce their pixels to one record per chip: row count, water count,
permanent-water count, and the float64 sum and non-finite count of every
feature. Everything after that (per-event and per-split totals, means, the
JSON artifact) is the same code for both, so the only difference left is how
each side adds up the pixels inside a chip.

    local   floodmap/data.valid_mask + floodmap/features.pixel_features per chip,
            exactly the rows of an unsampled scripts/export_pixel_table.py table
    spark   the Parquet written by scripts/spark_ingest.py, read without changes

Counts must match exactly; feature means must agree within MEAN_TOLERANCE.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from floodmap.columns import KEY_COLUMNS, LABEL_COLUMN, PERMANENT_COLUMN, feature_names
from floodmap.data import ChipReader, chip_event, valid_mask
from floodmap.features import pixel_features
from floodmap.normalize import NormStats

FORMAT = "floodmap-pixel-stats/1"
FEATURES = feature_names(optical=False)
MEAN_TOLERANCE = 1e-4
COUNT_FIELDS = ("rows", "water", "perm_water")
# Column types of the Spark pixel table (spark_ingest._output_schema), as Spark's simpleString names them.
SPARK_SCHEMA = {
    "chip_id": "string", "event": "string", "row": "smallint", "col": "smallint",
    **{name: "float" for name in FEATURES},
    LABEL_COLUMN: "tinyint", PERMANENT_COLUMN: "boolean",
}
assert tuple(SPARK_SCHEMA)[:4] == KEY_COLUMNS


def chip_record(chip_id: str, event: str, rows: int, water: int, perm_water: int,
                sums: Mapping[str, float], nonfinite: Mapping[str, int]) -> dict:
    """One chip's totals. Sums are over finite values only; non-finite values are counted instead."""
    missing = set(FEATURES) - set(sums) | set(FEATURES) - set(nonfinite)
    if missing:
        raise ValueError(f"{chip_id}: no totals for {', '.join(sorted(missing))}")
    return {
        "chip_id": chip_id, "event": event, "rows": int(rows), "water": int(water), "perm_water": int(perm_water),
        "sums": {name: float(sums[name]) for name in FEATURES},
        "nonfinite": {name: int(nonfinite[name]) for name in FEATURES},
    }


def chip_record_from_pixels(chip_id: str, values: np.ndarray, label: np.ndarray, perm_water: np.ndarray) -> dict:
    """Totals of one chip from its valid pixels: values (F, N), label (N,), perm_water (N,)."""
    if values.shape != (len(FEATURES), label.size) or perm_water.shape != label.shape:
        raise ValueError(f"{chip_id}: inconsistent pixel arrays {values.shape}, {label.shape}, {perm_water.shape}")
    bad = np.setdiff1d(np.unique(label), [0, 1])
    if bad.size:
        raise ValueError(f"{chip_id}: valid pixels with label values {bad.tolist()}")
    finite = np.isfinite(values)
    sums = np.where(finite, values, 0).astype(np.float64).sum(axis=1)
    return chip_record(chip_id, chip_event(chip_id), label.size, int((label == 1).sum()), int(perm_water.sum()),
                       dict(zip(FEATURES, sums.tolist())), dict(zip(FEATURES, (~finite).sum(axis=1).tolist())))


def local_chip_records(chip_ids: Iterable[str], reader: ChipReader, stats: NormStats) -> Iterator[dict]:
    """Per-chip totals straight from the GeoTIFFs, one chip in memory at a time.

    Same pixels and features as an unsampled export_pixel_table.py table: the
    valid pixels of floodmap.data.valid_mask, radar features only.
    """
    for chip_id in chip_ids:
        s1 = reader.s1(chip_id)
        label = reader.label(chip_id)
        valid = valid_mask(label, s1)
        features = pixel_features(s1, stats)
        yield chip_record_from_pixels(chip_id, features[:, valid], label[valid], reader.permanent_water(chip_id)[valid])


def check_split_lists(splits: Mapping[str, Sequence[str]]) -> None:
    """Refuse split lists that name a chip twice, within or across splits."""
    seen: dict[str, str] = {}
    for split, chips in splits.items():
        for chip in chips:
            if chip in seen:
                raise ValueError(f"{chip} is listed in {seen[chip]} and again in {split}")
            seen[chip] = split


def check_schema(fields: Mapping[str, str]) -> list[str]:
    """Differences between a table's column types and the Spark pixel table's."""
    problems = [f"missing column {name}" for name in SPARK_SCHEMA if name not in fields]
    problems += [f"unexpected column {name}" for name in fields if name not in SPARK_SCHEMA]
    problems += [f"column {name} is {fields[name]}, expected {kind}"
                 for name, kind in SPARK_SCHEMA.items() if name in fields and fields[name] != kind]
    return problems


def _totals(records: Sequence[dict]) -> dict:
    rows = sum(r["rows"] for r in records)
    nonfinite = {name: sum(r["nonfinite"][name] for r in records) for name in FEATURES}
    means = {}
    for name in FEATURES:
        finite_rows = rows - nonfinite[name]
        # fsum in chip-id order: the same result whatever order the chips arrived in.
        means[name] = math.fsum(r["sums"][name] for r in records) / finite_rows if finite_rows else None
    # Spark writes no rows for a chip without valid pixels, so only non-empty chips count.
    return {"chips": sum(1 for r in records if r["rows"]), **{field: sum(r[field] for r in records) for field in COUNT_FIELDS},
            "mean": means, "nonfinite": nonfinite}


def summarize_split(records: Iterable[dict]) -> dict:
    """Split totals, per-event totals and the per-chip records, all in a fixed order."""
    records = sorted(records, key=lambda r: r["chip_id"])
    duplicates = sorted(c for c, n in Counter(r["chip_id"] for r in records).items() if n > 1)
    if duplicates:
        raise ValueError(f"more than one record for chips: {', '.join(duplicates)}")
    wrong_event = [r["chip_id"] for r in records if r["event"] != chip_event(r["chip_id"])]
    if wrong_event:
        raise ValueError(f"event column disagrees with the chip id for: {', '.join(wrong_event[:10])}")
    events = sorted({r["event"] for r in records})
    return {
        **_totals(records),
        "events": {event: _totals([r for r in records if r["event"] == event]) for event in events},
        "per_chip": records,
    }


def artifact(source: str, splits: Mapping[str, Iterable[dict]], provenance: Mapping, checks: Mapping[str, int]) -> dict:
    return {
        "format": FORMAT, "source": source, "features": list(FEATURES),
        "provenance": dict(provenance), "checks": dict(checks),
        "splits": {split: summarize_split(records) for split, records in splits.items()},
    }


def save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")


def load(path: Path) -> dict:
    obj = json.loads(Path(path).read_text())
    if obj.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    return obj


def _close(a: float | None, b: float | None, tolerance: float) -> bool:
    return a is not None and b is not None and abs(a - b) <= tolerance


def compare(local: dict, spark: dict, tolerance: float = MEAN_TOLERANCE) -> tuple[list[str], list[str]]:
    """(errors, warnings) between a local reference and a Spark-side artifact.

    Errors: any count that differs, any mean further apart than the tolerance,
    a missing or extra split, event or chip, different features or
    normalization statistics, or a failed table check. Warnings: provenance the
    Spark side did not state, so it cannot be checked.
    """
    errors, warnings = [], []
    for side in (local, spark):
        errors += [f"{side['source']}: check {name} = {value}" for name, value in sorted(side["checks"].items()) if value]
    if local["features"] != spark["features"]:
        errors.append(f"feature columns differ: {local['features']} vs {spark['features']}")
        return errors, warnings

    for key in ("norm_stats_sha256", "dataset_version", "optical"):
        mine, theirs = local["provenance"].get(key), spark["provenance"].get(key)
        if theirs is None:
            warnings.append(f"spark side does not state {key}; cannot confirm it is {mine!r}")
        elif mine != theirs:
            errors.append(f"{key} differs: local {mine!r}, spark {theirs!r}")

    for split, mine in local["splits"].items():
        theirs = spark["splits"].get(split)
        if theirs is None:
            errors.append(f"{split}: missing from the spark side")
            continue
        errors += _compare_totals(split, mine, theirs, tolerance)
        for event in sorted(set(mine["events"]) | set(theirs["events"])):
            if event not in theirs["events"] or event not in mine["events"]:
                errors.append(f"{split}/{event}: only on the {'local' if event in mine['events'] else 'spark'} side")
            else:
                errors += _compare_totals(f"{split}/{event}", mine["events"][event], theirs["events"][event], tolerance)
        errors += _compare_chips(split, mine["per_chip"], theirs["per_chip"], tolerance)
    errors += [f"{split}: only on the spark side" for split in sorted(set(spark["splits"]) - set(local["splits"]))]
    return errors, warnings


def _compare_totals(where: str, mine: dict, theirs: dict, tolerance: float) -> list[str]:
    errors = [f"{where}: {field} local {mine[field]} vs spark {theirs[field]}"
              for field in ("chips", *COUNT_FIELDS) if mine[field] != theirs[field]]
    errors += [f"{where}: non-finite {name} local {mine['nonfinite'][name]} vs spark {theirs['nonfinite'][name]}"
               for name in FEATURES if mine["nonfinite"][name] != theirs["nonfinite"][name]]
    errors += [f"{where}: mean {name} local {mine['mean'][name]!r} vs spark {theirs['mean'][name]!r}"
               for name in FEATURES if not _close(mine["mean"][name], theirs["mean"][name], tolerance)
               and not (mine["mean"][name] is None and theirs["mean"][name] is None)]
    return errors


def _compare_chips(split: str, mine: list[dict], theirs: list[dict], tolerance: float, limit: int = 20) -> list[str]:
    """Chip-level differences, to point at where a total went wrong. Spark writes no rows for empty chips."""
    a = {r["chip_id"]: r for r in mine if r["rows"]}
    b = {r["chip_id"]: r for r in theirs}
    errors = [f"{split}/{chip}: only on the {'local' if chip in a else 'spark'} side" for chip in sorted(set(a) ^ set(b))]
    for chip in sorted(set(a) & set(b)):
        errors += [f"{split}/{chip}: {field} local {a[chip][field]} vs spark {b[chip][field]}"
                   for field in COUNT_FIELDS if a[chip][field] != b[chip][field]]
        rows = a[chip]["rows"]
        errors += [f"{split}/{chip}: non-finite {name} local {a[chip]['nonfinite'][name]} vs spark {b[chip]['nonfinite'][name]}"
                   for name in FEATURES if a[chip]["nonfinite"][name] != b[chip]["nonfinite"][name]]
        errors += [f"{split}/{chip}: mean {name} differs by more than {tolerance}" for name in FEATURES
                   if a[chip]["nonfinite"][name] == b[chip]["nonfinite"][name]
                   and abs(a[chip]["sums"][name] - b[chip]["sums"][name]) > tolerance * max(rows - a[chip]["nonfinite"][name], 1)]
    if len(errors) > limit:
        errors = errors[:limit] + [f"{split}: {len(errors) - limit} more chip-level differences"]
    return errors
