import numpy as np
import pytest

pyspark = pytest.importorskip("pyspark")

from pyspark.ml import Pipeline  # noqa: E402
from pyspark.ml.classification import RandomForestClassifier  # noqa: E402
from pyspark.ml.feature import VectorAssembler  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

from floodmap.columns import LABEL_COLUMN, PERMANENT_COLUMN, feature_names  # noqa: E402
from scripts.train_rf_spark import make_classifier, parse_args, score  # noqa: E402


def test_parse_args_requires_valid_unless_leave_one_event_out():
    with pytest.raises(SystemExit):
        parse_args(["--train", "train.parquet"])

    args = parse_args(["--train", "train.parquet", "--leave-one-event-out"])
    assert args.leave_one_event_out is True
    assert args.valid is None


def test_make_classifier_builds_assembler_and_rf_pipeline():
    args = parse_args([
        "--train", "train.parquet",
        "--valid", "valid.parquet",
        "--optical",
        "--num-trees", "12",
        "--max-depth", "5",
        "--seed", "7",
    ])
    pipeline = make_classifier(args)
    assert isinstance(pipeline, Pipeline)
    assembler, rf = pipeline.getStages()
    assert isinstance(assembler, VectorAssembler)
    assert isinstance(rf, RandomForestClassifier)
    assert list(assembler.getInputCols()) == list(feature_names(optical=True))
    assert rf.getLabelCol() == LABEL_COLUMN
    assert rf.getNumTrees() == 12
    assert rf.getMaxDepth() == 5
    assert rf.getSeed() == 7


def test_rf_pipeline_fits_and_scores_synthetic_pixels():
    spark = (
        SparkSession.builder.master("local[1]")
        .appName("test-rf-spark")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        names = list(feature_names(optical=False))
        rng = np.random.default_rng(0)
        n_rows = 400
        features = rng.normal(size=(n_rows, len(names)))
        labels = (features[:, names.index("vh_mean7")] < 0.0).astype(int)

        rows = []
        for idx in range(n_rows):
            row = {name: float(features[idx, j]) for j, name in enumerate(names)}
            row["chip_id"] = f"chip_{idx % 4}"
            row["event"] = "test_event"
            row[LABEL_COLUMN] = int(labels[idx])
            row[PERMANENT_COLUMN] = False
            rows.append(row)

        df = spark.createDataFrame(rows)
        args = parse_args([
            "--train", "train.parquet",
            "--valid", "valid.parquet",
            "--num-trees", "15",
            "--max-depth", "4",
            "--min-instances-per-node", "2",
        ])
        model = make_classifier(args).fit(df)
        scores = score(model, df)
        summary = scores.summary()
        assert "at_best_threshold" in summary
        assert summary["at_best_threshold"]["iou"] > 0.75
    finally:
        spark.stop()