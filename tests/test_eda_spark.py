"""The Spark EDA path agrees with the local one.

Most tests need no Spark: they feed floodmap.eda_spark the same pandas batches
mapInPandas would and add the records up with pandas group-bys, as the Spark
job does. The last test runs the real job in local mode when PySpark is
installed (for example on the cluster).
"""

import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from floodmap.data import HAND_DIR, SPLIT_DIR
from floodmap.eda import COUNT_FIELDS, ClassHistograms, histogram_records, histograms_from_records, moment_records, write_tables
from floodmap.eda_spark import RECORD_COLUMNS, chip_batches, chip_frame, spark_schema_ddl
from scripts.compare_eda import compare_dirs
from scripts.eda_spark import check_chips, parse_split_file, raster_paths
from tests.test_data import write_tif
from tests.test_eda import small_chip

CHIPS = {"train": ["Ghana_1", "Spain_2", "Ghana_4"], "valid": ["Spain_3"]}


def chip_rasters(chip_id: str):
    """Different values per chip, with out-of-range radar so the under- and overflow bins are used."""
    label, s1 = small_chip()
    seed = int(chip_id.split("_")[1])
    s1 = s1 + np.random.default_rng(seed).normal(0, 2, s1.shape).astype(np.float32)
    s1[0, 0, 0] = -75.0 if seed % 2 else 25.0
    if chip_id == "Ghana_4":
        label[:] = -1  # a chip without valid pixels
    return label, s1


@pytest.fixture
def root(tmp_path):
    hand = tmp_path / "data" / HAND_DIR
    for chip in (c for ids in CHIPS.values() for c in ids):
        label, s1 = chip_rasters(chip)
        write_tif(hand / "S1Hand" / f"{chip}_S1Hand.tif", s1)
        write_tif(hand / "LabelHand" / f"{chip}_LabelHand.tif", label[None].astype(np.int16))
    splits = tmp_path / "data" / SPLIT_DIR
    splits.mkdir(parents=True)
    for split, ids in CHIPS.items():
        (splits / f"flood_{split}_data.csv").write_text("".join(f"{c}_S1Hand.tif,{c}_LabelHand.tif\n" for c in ids))
    return tmp_path / "data"


@pytest.fixture
def local_tables(root, tmp_path, monkeypatch):
    from scripts import eda_counts

    out = tmp_path / "local"
    monkeypatch.setattr(sys, "argv", ["eda_counts.py", "--root", str(root), "--out", str(out)])
    assert eda_counts.main() == 0
    return out


def test_records_add_up_like_merged_histograms():
    a, b = ClassHistograms(), ClassHistograms()
    for hist, chip in ((a, "Ghana_1"), (b, "Spain_2")):
        hist.add_chip(*chip_rasters(chip))
    # What Spark does: sum the records of every chip per key.
    bins = pd.DataFrame(histogram_records(a) + histogram_records(b)).groupby(["band", "class", "bin"], as_index=False).sum()
    moments = (pd.DataFrame(moment_records(a) + moment_records(b)).groupby(["band", "class"], as_index=False)
               .agg(n=("n", "sum"), total=("total", "sum"), total_sq=("total_sq", "sum"), lo=("lo", "min"), hi=("hi", "max")))
    rebuilt = histograms_from_records(bins.to_dict("records"), moments.to_dict("records"))
    a.merge(b)
    for key, h in a.hist.items():
        r = rebuilt.hist[key]
        assert np.array_equal(h.counts, r.counts) and (h.below, h.above, h.n, h.lo, h.hi) == (r.below, r.above, r.n, r.lo, r.hi)
        assert r.total == pytest.approx(h.total) and r.total_sq == pytest.approx(h.total_sq)
    assert a.hist["vv", "not_water"].below + a.hist["vv", "not_water"].above + a.hist["vv", "water"].below \
        + a.hist["vv", "water"].above == 2  # one out-of-range pixel per chip


def test_rebuilt_histograms_refuse_bins_that_disagree_with_the_moments():
    hist = ClassHistograms()
    hist.add_chip(*chip_rasters("Ghana_1"))
    bins = histogram_records(hist)[1:]
    with pytest.raises(ValueError, match="bins hold"):
        histograms_from_records(bins, moment_records(hist))
    with pytest.raises(ValueError, match="outside"):
        histograms_from_records([{"band": "vv", "class": "water", "bin": 10_000, "pixels": 1}], [])


def test_chip_frame_has_the_record_schema():
    frame = chip_frame("train", "Ghana_1", *chip_rasters("Ghana_1"))
    assert tuple(frame.columns) == RECORD_COLUMNS
    assert spark_schema_ddl().count(",") == len(RECORD_COLUMNS) - 1
    chip = frame[frame.record == "chip"]
    assert len(chip) == 1 and int(chip.pixels.iloc[0]) == 16 and int(chip.valid.iloc[0]) == 11
    assert frame[frame.record == "bin"].bin_pixels.sum() == 2 * 11  # two bands x valid pixels


def test_all_invalid_chip_serializes_null_text_columns_as_arrow_arrays():
    frame = chip_frame("train", "Ghana_4", *chip_rasters("Ghana_4"))
    assert frame.record.tolist() == ["chip"]
    assert frame.valid.tolist() == [0]
    for name in ("band", "class"):
        column = frame[name]
        array = pa.Array.from_pandas(column, mask=column.isna(), type=pa.string())
        assert isinstance(array, pa.StringArray)
        assert array.to_pylist() == [None]


def emulate_spark(root, chips: dict[str, list[str]], batch_size: int) -> tuple[dict, dict]:
    """The Spark job with pandas: input rows sorted by chip, cut into batches, reduced, then summed per key."""
    rows = []
    for path, split, chip, kind in raster_paths(str(root), chips):
        with open(path, "rb") as handle:
            rows.append({"split": split, "chip_id": chip, "kind": kind, "content": handle.read()})
    table = pd.DataFrame(rows).sort_values(["chip_id", "kind"], kind="stable")
    batches = (table.iloc[i:i + batch_size] for i in range(0, len(table), batch_size))
    records = pd.concat(list(chip_batches(batches)), ignore_index=True)

    chip_rows = records[records.record == "chip"]
    by_id = {(r.split, r.chip_id): r for r in chip_rows.itertuples()}
    ordered = {s: [{"chip_id": c, "event": by_id[s, c].event, **{f: int(getattr(by_id[s, c], f)) for f in COUNT_FIELDS}}
                   for c in ids] for s, ids in chips.items()}
    bins = records[records.record == "bin"].groupby(["split", "band", "class", "bin"], as_index=False).agg(pixels=("bin_pixels", "sum"))
    moments = (records[records.record == "moment"].groupby(["split", "band", "class"], as_index=False)
               .agg(n=("n", "sum"), total=("total", "sum"), total_sq=("total_sq", "sum"), lo=("lo", "min"), hi=("hi", "max")))
    histograms = {s: histograms_from_records(bins[bins.split == s].to_dict("records"),
                                             moments[moments.split == s].to_dict("records")) for s in chips}
    return ordered, histograms


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_spark_path_writes_the_same_tables_as_the_local_script(root, local_tables, tmp_path, batch_size):
    # Batches of 1 and 3 cut a chip's two rasters apart; the reducer must carry them across.
    ordered, histograms = emulate_spark(root, CHIPS, batch_size)
    out = tmp_path / f"emulated_{batch_size}"
    write_tables(out, ordered, histograms)
    assert compare_dirs(local_tables, out) == []


def test_comparison_reports_any_changed_count(local_tables, tmp_path):
    changed = tmp_path / "changed"
    changed.mkdir()
    for path in local_tables.glob("*.csv"):
        (changed / path.name).write_text(path.read_text())
    events = pd.read_csv(changed / "b1_events.csv")
    events.loc[0, "water"] += 1
    events.to_csv(changed / "b1_events.csv", index=False)
    errors = compare_dirs(local_tables, changed)
    assert len(errors) == 1 and "water" in errors[0]
    (changed / "b2_summary.csv").unlink()
    assert any("missing" in e for e in compare_dirs(local_tables, changed))


def test_chip_batches_refuse_a_chip_without_both_rasters(root):
    content = (root / HAND_DIR / "S1Hand" / "Ghana_1_S1Hand.tif").read_bytes()
    batch = pd.DataFrame([{"split": "train", "chip_id": "Ghana_1", "kind": "s1", "content": content}])
    with pytest.raises(ValueError, match="missing raster"):
        list(chip_batches(iter([batch])))


def test_split_parsing_and_held_out_checks():
    assert parse_split_file(b"Ghana_1_S1Hand.tif,Ghana_1_LabelHand.tif\n\nSpain_2_S1Hand.tif,x\n") == ["Ghana_1", "Spain_2"]
    with pytest.raises(ValueError, match="held-out"):
        check_chips({"train": ["Ghana_1", "Bolivia_7"]})
    with pytest.raises(ValueError, match="again"):
        check_chips({"train": ["Ghana_1"], "valid": ["Ghana_1"]})


def test_spark_job_matches_the_local_script(root, local_tables, tmp_path, monkeypatch):
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    from scripts import eda_spark

    SparkSession.builder.master("local[2]").appName("test-eda-spark").config("spark.ui.enabled", "false").getOrCreate()
    out = tmp_path / "spark"
    monkeypatch.setattr(sys, "argv", ["eda_spark.py", "--input-root", root.as_uri(), "--out", str(out), "--partitions", "3"])
    assert eda_spark.main() == 0
    assert compare_dirs(local_tables, out) == []
