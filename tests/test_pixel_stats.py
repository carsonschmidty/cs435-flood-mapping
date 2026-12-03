import json
import random

import numpy as np
import pandas as pd
import pytest

from floodmap.columns import LABEL_COLUMN, PERMANENT_COLUMN
from floodmap.data import chip_event, valid_mask
from floodmap.features import pixel_features
from floodmap.pixel_stats import (
    FEATURES,
    SPARK_SCHEMA,
    artifact,
    check_schema,
    check_split_lists,
    chip_record,
    chip_record_from_pixels,
    compare,
    load,
    local_chip_records,
    save,
    summarize_split,
)

CHIPS = ["Ghana_1", "Ghana_2", "India_3"]
PROVENANCE = {"norm_stats_sha256": "abc", "dataset_version": "v1.1", "optical": False}
CLEAN = {"duplicate_pixels": 0, "schema_problems": 0, "null_keys": 0, "bad_labels": 0}


def local_artifact(reader, stats, splits=None):
    splits = splits or {"train": CHIPS[:2], "valid": CHIPS[2:]}
    return artifact("local-geotiff", {s: local_chip_records(c, reader, stats) for s, c in splits.items()}, PROVENANCE, CLEAN)


def pixel_table(chips, reader, stats):
    """The rows the Spark job writes for these chips, in a deliberately different order."""
    parts = []
    for chip in chips:
        s1, label = reader.s1(chip), reader.label(chip)
        valid = valid_mask(label, s1)
        rows, cols = np.nonzero(valid)
        part = pd.DataFrame(pixel_features(s1, stats)[:, rows, cols].T, columns=list(FEATURES))
        part.insert(0, "col", cols.astype(np.int16))
        part.insert(0, "row", rows.astype(np.int16))
        part.insert(0, "event", chip_event(chip))
        part.insert(0, "chip_id", chip)
        part[LABEL_COLUMN] = label[rows, cols]
        part[PERMANENT_COLUMN] = reader.permanent_water(chip)[rows, cols]
        parts.append(part)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=0)


def spark_like_records(table):
    """What scripts/pixel_stats_spark.py computes, with pandas: per-chip sums of the stored float32 values."""
    records = []
    for (chip, event), group in table.groupby(["chip_id", "event"], sort=False):
        values = group[list(FEATURES)].to_numpy(np.float64)
        finite = np.isfinite(values)
        records.append(chip_record(chip, event, len(group), int((group[LABEL_COLUMN] == 1).sum()),
                                   int(group[PERMANENT_COLUMN].sum()),
                                   dict(zip(FEATURES, np.where(finite, values, 0).sum(axis=0))),
                                   dict(zip(FEATURES, (~finite).sum(axis=0)))))
    return records


def spark_artifact(reader, stats, splits=None):
    splits = splits or {"train": CHIPS[:2], "valid": CHIPS[2:]}
    return artifact("spark-parquet", {s: spark_like_records(pixel_table(c, reader, stats)) for s, c in splits.items()},
                    PROVENANCE, CLEAN)


# Counts and sums of the local reference


def test_local_records_count_every_valid_pixel(reader, stats):
    record = next(local_chip_records(["Ghana_1"], reader, stats))
    label = reader.label("Ghana_1")
    valid = valid_mask(label, reader.s1("Ghana_1"))
    assert record["rows"] == reader.valid_per_chip == valid.sum()
    assert record["water"] == (label[valid] == 1).sum()
    assert record["perm_water"] == reader.permanent_water("Ghana_1")[valid].sum()
    features = pixel_features(reader.s1("Ghana_1"), stats)[:, valid].astype(np.float64)
    for index, name in enumerate(FEATURES):
        assert record["sums"][name] == pytest.approx(features[index].sum(), rel=1e-12)
        assert record["nonfinite"][name] == 0


def test_event_and_split_means_are_pooled_over_pixels_not_chips(reader, stats):
    split = local_artifact(reader, stats)["splits"]["train"]
    ghana = split["events"]["Ghana"]
    assert ghana["chips"] == 2 and ghana["rows"] == 2 * reader.valid_per_chip
    values = np.concatenate([pixel_features(reader.s1(c), stats)[:, valid_mask(reader.label(c), reader.s1(c))]
                             for c in CHIPS[:2]], axis=1).astype(np.float64)
    for index, name in enumerate(FEATURES):
        assert ghana["mean"][name] == pytest.approx(values[index].mean(), abs=1e-9)
    assert split["rows"] == ghana["rows"] and split["water"] == ghana["water"]


def test_non_finite_values_are_counted_and_left_out_of_the_mean():
    values = np.ones((len(FEATURES), 4), dtype=np.float32)
    values[0, 1] = np.nan
    values[0, 2] = 3.0
    record = chip_record_from_pixels("Ghana_1", values, np.array([0, 1, 1, 0], dtype=np.int8), np.zeros(4, bool))
    assert record["nonfinite"][FEATURES[0]] == 1 and record["sums"][FEATURES[0]] == 5.0
    split = summarize_split([record])
    assert split["mean"][FEATURES[0]] == pytest.approx(5.0 / 3) and split["mean"][FEATURES[1]] == 1.0


def test_artifact_does_not_depend_on_record_order(reader, stats, tmp_path):
    records = list(local_chip_records(CHIPS, reader, stats))
    shuffled = records[:]
    random.Random(1).shuffle(shuffled)
    save(artifact("local-geotiff", {"train": records}, PROVENANCE, CLEAN), tmp_path / "a.json")
    save(artifact("local-geotiff", {"train": shuffled}, PROVENANCE, CLEAN), tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert load(tmp_path / "a.json")["splits"]["train"]["rows"] == 3 * reader.valid_per_chip


# Missing, duplicate and invalid records


def test_duplicate_chips_are_refused():
    with pytest.raises(ValueError, match="listed in train and again in valid"):
        check_split_lists({"train": ["Ghana_1"], "valid": ["Ghana_1"]})
    with pytest.raises(ValueError, match="listed in train and again in train"):
        check_split_lists({"train": ["Ghana_1", "Ghana_1"]})
    record = chip_record_from_pixels("Ghana_1", np.ones((len(FEATURES), 1), np.float32), np.zeros(1, np.int8),
                                     np.zeros(1, bool))
    with pytest.raises(ValueError, match="more than one record"):
        summarize_split([record, record])


def test_invalid_pixel_records_are_refused():
    ones = np.ones((len(FEATURES), 2), np.float32)
    with pytest.raises(ValueError, match="label values \\[-1\\]"):
        chip_record_from_pixels("Ghana_1", ones, np.array([0, -1], np.int8), np.zeros(2, bool))
    with pytest.raises(ValueError, match="inconsistent pixel arrays"):
        chip_record_from_pixels("Ghana_1", ones[:3], np.zeros(2, np.int8), np.zeros(2, bool))
    with pytest.raises(ValueError, match="no totals for"):
        chip_record("Ghana_1", "Ghana", 1, 0, 0, {}, {})
    record = chip_record_from_pixels("Ghana_1", ones, np.zeros(2, np.int8), np.zeros(2, bool))
    with pytest.raises(ValueError, match="event column disagrees"):
        summarize_split([{**record, "event": "India"}])


def test_missing_raster_stops_the_local_run(reader, stats):
    class Missing(type(reader)):
        def s1(self, chip_id):
            raise FileNotFoundError(chip_id)

    with pytest.raises(FileNotFoundError):
        list(local_chip_records(["Ghana_1"], Missing(), stats))


# Schema of the Spark table


def test_spark_schema_matches_the_ingest_job():
    assert check_schema(SPARK_SCHEMA) == []
    fields = {**SPARK_SCHEMA, "row": "int", "ndwi": "float"}
    fields.pop(PERMANENT_COLUMN)
    assert sorted(check_schema(fields)) == sorted([
        f"missing column {PERMANENT_COLUMN}", "unexpected column ndwi", "column row is int, expected smallint"])


def test_spark_schema_follows_the_ingest_output_schema():
    # The ingest job's schema needs pyspark; check it when pyspark is installed.
    pytest.importorskip("pyspark")
    from scripts.spark_ingest import _output_schema

    fields = {field.name: field.dataType.simpleString() for field in _output_schema(optical=False, weak=False).fields}
    assert check_schema(fields) == []


# Local against Spark


def test_identical_tables_compare_clean_despite_a_different_summation_order(reader, stats):
    errors, warnings = compare(local_artifact(reader, stats), spark_artifact(reader, stats))
    assert errors == [] and warnings == []


def test_a_single_missing_pixel_is_an_exact_count_mismatch(reader, stats):
    spark = spark_artifact(reader, stats)
    spark_chips = spark_like_records(pixel_table(CHIPS[:2], reader, stats).iloc[1:])
    spark["splits"]["train"] = summarize_split(spark_chips)
    errors, _ = compare(local_artifact(reader, stats), spark)
    assert any("train: rows" in e for e in errors) and any("train/Ghana: rows" in e for e in errors)


def test_nonfinite_counts_cannot_move_between_chips_in_one_event(reader, stats):
    feature = FEATURES[0]
    local = local_artifact(reader, stats)
    spark = spark_artifact(reader, stats)
    for summary, affected_chip in ((local, "Ghana_1"), (spark, "Ghana_2")):
        records = summary["splits"]["train"]["per_chip"]
        affected = next(record for record in records if record["chip_id"] == affected_chip)
        affected["nonfinite"][feature] = 1
        summary["splits"]["train"] = summarize_split(records)

    errors, _ = compare(local, spark)
    assert errors == [
        f"train/Ghana_1: non-finite {feature} local 1 vs spark 0",
        f"train/Ghana_2: non-finite {feature} local 0 vs spark 1",
    ]


def test_means_must_agree_within_the_tolerance(reader, stats):
    local = local_artifact(reader, stats)
    name = FEATURES[3]
    for shift, ok in ((5e-5, True), (2e-4, False)):
        spark = json.loads(json.dumps(local))
        spark["source"] = "spark-parquet"
        spark["splits"]["valid"]["events"]["India"]["mean"][name] += shift
        errors, _ = compare(local, spark)
        assert (errors == []) is ok, errors


def test_missing_and_extra_chips_and_events_are_reported(reader, stats):
    local = local_artifact(reader, stats)
    spark = spark_artifact(reader, stats, {"train": ["Ghana_1", "Ghana_4"], "valid": ["India_3"]})
    errors, _ = compare(local, spark)
    assert "train/Ghana_2: only on the local side" in errors
    assert "train/Ghana_4: only on the spark side" in errors

    spark = spark_artifact(reader, stats, {"train": ["Ghana_1", "Ghana_2", "India_5"], "valid": ["India_3"]})
    errors, _ = compare(local, spark)
    assert "train/India: only on the spark side" in errors


def test_chip_without_valid_pixels_needs_no_spark_rows(reader, stats):
    empty = chip_record("Ghana_9", "Ghana", 0, 0, 0, dict.fromkeys(FEATURES, 0.0), dict.fromkeys(FEATURES, 0))
    local = local_artifact(reader, stats)
    local["splits"]["train"] = summarize_split(local["splits"]["train"]["per_chip"] + [empty])
    errors, _ = compare(local, spark_artifact(reader, stats))
    assert errors == []


def test_provenance_and_table_checks_are_compared(reader, stats):
    local = local_artifact(reader, stats)
    spark = spark_artifact(reader, stats)
    spark["provenance"]["norm_stats_sha256"] = "other"
    spark["provenance"]["optical"] = None
    spark["checks"]["duplicate_pixels"] = 7
    errors, warnings = compare(local, spark)
    assert "norm_stats_sha256 differs: local 'abc', spark 'other'" in errors
    assert "spark-parquet: check duplicate_pixels = 7" in errors
    assert warnings == ["spark side does not state optical; cannot confirm it is False"]

    spark = spark_artifact(reader, stats)
    spark["features"] = spark["features"][:-1]
    assert compare(local, spark)[0][0].startswith("feature columns differ")
    del spark["splits"]["valid"]
    spark["features"] = local["features"]
    assert "valid: missing from the spark side" in compare(local, spark)[0]


def test_artifact_file_is_strict_json(tmp_path, reader, stats):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError, match="is not a floodmap-pixel-stats/1 file"):
        load(path)
    bad = local_artifact(reader, stats)
    bad["splits"]["train"]["mean"][FEATURES[0]] = float("nan")
    with pytest.raises(ValueError):
        save(bad, path)
