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
pip install -e ".[dev]"
pytest
```

## Layout

| Path | Purpose |
|---|---|
| `floodmap/models/` | candidate models, one module each |
| `tests/` | unit tests, one file per model |
