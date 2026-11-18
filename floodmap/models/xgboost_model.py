"""XGBoost water classifier: one prediction per pixel, from a row of features.

The model sees a table, not an image. Each row is one pixel and each column one
feature, so anything it should know about a pixel's surroundings has to arrive
as a feature. That is what the texture columns are for.

    radar    vv, vh, vv_minus_vh           backscatter in dB
    texture  {vv,vh}_{mean,std}{3,7}       mean and standard deviation over a
                                           3 x 3 and a 7 x 7 window
    optical  ndwi, mndwi                   Sentinel-2 water indices (optional)

make_classifier builds the single-machine model and make_spark_classifier the
distributed one. Both read their hyperparameters from PARAMS, so the two stay
in step.
"""

from __future__ import annotations

from xgboost import XGBClassifier

TEXTURE_WINDOWS = (3, 7)
RADAR_FEATURES = ("vv", "vh", "vv_minus_vh")
TEXTURE_FEATURES = tuple(
    f"{band}_{stat}{window}" for window in TEXTURE_WINDOWS for band in ("vv", "vh") for stat in ("mean", "std")
)
OPTICAL_FEATURES = ("ndwi", "mndwi")
LABEL_COLUMN = "label"

PARAMS = {
    "tree_method": "hist",  # split on 256 histogram bins per feature instead of every value
    "max_bin": 256,
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,  # each tree sees 80% of the rows
    "colsample_bytree": 0.8,  # and 80% of the features
    "min_child_weight": 10,  # no leaf for a handful of pixels
    "eval_metric": "logloss",
}
ROUNDS = 400


def feature_names(optical: bool = False) -> tuple[str, ...]:
    """Feature columns in model order. `optical` adds the Sentinel-2 water indices."""
    return RADAR_FEATURES + TEXTURE_FEATURES + (OPTICAL_FEATURES if optical else ())


def make_classifier(rounds: int = ROUNDS, device: str = "cpu", seed: int = 0, **overrides) -> XGBClassifier:
    """The single-machine model.

    Fit it on a table whose columns are feature_names(), in that order, with
    labels 0 (not water) and 1 (water). predict_proba(...)[:, 1] is the water
    probability. Keyword arguments replace entries of PARAMS.
    """
    return XGBClassifier(n_estimators=rounds, device=device, random_state=seed, **{**PARAMS, **overrides})


def make_spark_classifier(
    optical: bool = False, rounds: int = ROUNDS, num_workers: int = 4, device: str = "cpu", seed: int = 0, **overrides
):
    """The same model, trained on a Spark DataFrame with one column per feature.

    `num_workers` is the number of Spark tasks that train in parallel. The
    fitted model's get_booster() is an ordinary XGBoost booster, so a model
    trained on the cluster can be used without Spark afterwards.
    """
    from xgboost.spark import SparkXGBClassifier  # needs pyspark, so it is imported only here

    return SparkXGBClassifier(
        features_col=list(feature_names(optical)),
        label_col=LABEL_COLUMN,
        num_workers=num_workers,
        device=device,
        n_estimators=rounds,
        random_state=seed,
        **{**PARAMS, **overrides},
    )
