# Flood mapping on Sen1Floods11

CS435 term project: Large-Scale Flood Mapping Using Satellite Imagery and
Machine Learning. The goal is a per-pixel water map for each Sentinel-1 chip of
the [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) dataset, and
from it a ranked list of the chips with the most flooding.

This repository holds the project code. Data preprocessing, training and
evaluation are not here yet.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -e ".[dev]"                             # add ",spark" for the Spark classifier
pytest
```

## Models

Every model answers the same question for every pixel of a chip: what is the
probability that this pixel is water? A chip is 512 x 512 pixels at 10 m.

### XGBoost pixel classifier

`floodmap/models/xgboost_model.py`

Gradient-boosted decision trees over a table with one row per pixel. A tree
model has no notion of neighbouring pixels, so the surroundings of a pixel are
given to it as features: the mean and standard deviation of the backscatter in
a small window around it.

| Column | Meaning |
|---|---|
| `vv`, `vh` | Sentinel-1 backscatter in dB |
| `vv_minus_vh` | `vv - vh` |
| `{vv,vh}_{mean,std}{3,7}` | mean and standard deviation over a 3 x 3 or 7 x 7 window, 8 columns |
| `ndwi`, `mndwi` | `(B3 - B8) / (B3 + B8)` and `(B3 - B11) / (B3 + B11)` from Sentinel-2, optional |
| `label` | 0 not water, 1 water |

These 11 radar columns (13 with the optical ones) are the contract with the
preprocessing job: `feature_names()` returns them in model order. A window
uses only the pixels that exist, so it shrinks at a chip edge or next to
missing radar instead of being padded. It never crosses into another chip, so
the features can be computed one chip at a time.

```python
from floodmap.models.xgboost_model import feature_names, make_classifier, make_spark_classifier

model = make_classifier()                       # single machine
model.fit(table[list(feature_names())], table["label"])
water_probability = model.predict_proba(table[list(feature_names())])[:, 1]

spark_model = make_spark_classifier(num_workers=8).fit(pixels)   # pixels: a Spark DataFrame
```

Both constructors share one set of hyperparameters (`PARAMS`): 400 trees of
depth 8, learning rate 0.1, histogram splits, each tree grown on 80% of the
rows and 80% of the features.

Water is about a tenth of the pixels. If the training rows are sampled to
balance the classes, the predicted probabilities run high, and the cut-off
between water and not water has to be chosen on validation chips instead of
being left at 0.5.

## Layout

| Path | Purpose |
|---|---|
| `floodmap/models/` | candidate models, one module each |
| `tests/` | unit tests, one file per model |
