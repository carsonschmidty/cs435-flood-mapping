import numpy as np
import pytest

from floodmap.models.xgboost_model import PARAMS, feature_names, make_classifier, make_spark_classifier


def test_feature_names_are_the_table_contract():
    radar = feature_names()
    assert radar[:3] == ("vv", "vh", "vv_minus_vh")
    assert len(radar) == 11 and len(set(radar)) == 11
    assert {"vv_mean3", "vv_std3", "vh_mean7", "vh_std7"} <= set(radar)
    # The optical features come last, so a radar-only table is a prefix of the full one.
    assert feature_names(optical=True) == radar + ("ndwi", "mndwi")


def test_classifier_learns_that_dark_pixels_are_water():
    names = feature_names()
    rng = np.random.default_rng(0)
    features = rng.normal(size=(6000, len(names))).astype(np.float32)
    labels = (features[:, names.index("vh_mean7")] < -0.5).astype(int)  # low backscatter means water

    model = make_classifier(rounds=40).fit(features[:4000], labels[:4000])
    probability = model.predict_proba(features[4000:])[:, 1]

    assert probability.min() >= 0 and probability.max() <= 1
    assert ((probability >= 0.5) == labels[4000:]).mean() > 0.97
    assert names[int(np.argmax(model.feature_importances_))] == "vh_mean7"


def test_classifier_uses_the_shared_hyperparameters():
    params = make_classifier(rounds=7, seed=3).get_params()
    assert {key: params[key] for key in PARAMS} == PARAMS
    assert params["n_estimators"] == 7 and params["random_state"] == 3
    assert make_classifier(max_depth=4).get_params()["max_depth"] == 4


def test_spark_classifier_matches_the_single_machine_one():
    pytest.importorskip("pyspark")
    model = make_spark_classifier(optical=True, rounds=7, num_workers=2)
    # xgboost.spark stores the constructor's features_col and label_col under these names.
    assert model.getOrDefault("features_cols") == list(feature_names(optical=True))
    assert model.getOrDefault("labelCol") == "label"
    assert model.getOrDefault("num_workers") == 2
    assert model.getOrDefault("n_estimators") == 7
    for key, value in PARAMS.items():
        assert model.getOrDefault(key) == value
