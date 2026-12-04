# Roadmap: the proposal as steps

This file turns the project proposal ("Large-Scale Flood Mapping Using
Satellite Imagery and Machine Learning") into steps that a person or a coding
agent can pick up and finish without asking anyone. Every step has the same
fields, so it can be read top to bottom or searched by ID.

Updated December 3, 2026 against `main` at `3ca0824`. Branch-only work is identified separately.

**Status key:** ✅ done · 🟡 partly done · ⬜ not started · ❓ needs a team decision

**Step fields:**

- **Status**, **Owner** (from the proposal timeline; reassign freely)
- **Needs**: steps that must be done first
- **Do**: the work, in order
- **Output**: the files it leaves behind
- **Done when**: a check anyone can run or look at
- **Proposal**: the section of the proposal it comes from

---

## 1. Audit summary

### What the repo already does well

- One shared definition of "a valid pixel", the splits and the held-out data
  (`floodmap/data.py`), so every model is scored on the same pixels.
- Normalization from the training split only (`artifacts/norm_stats.json`).
- Per-pixel features exactly as proposed: VV, VH, VV−VH, 3×3 and 7×7 window
  mean and std, NDWI and MNDWI (`floodmap/features.py`).
- One scorer for every model: water IoU, precision, recall, per event, per
  chip, flooded area without permanent water, and an uncertainty number per
  chip (`floodmap/metrics.py`).
- Working models: Otsu reference, XGBoost on one machine, XGBoost on Spark
  (with `sampleBy` and leave-one-event-out), and U-Net on radar only and on
  radar + optical. Reference results are in the README.
- Unit tests that need no dataset. On a Mac, 25 pass; the 2 XGBoost test
  files need `brew install libomp` first (an environment issue, not a bug).

### What the proposal promises that is not built yet

| # | Gap | Why it matters | Step |
|---|---|---|---|
| 1 | **Spark preprocessing ran on Frankfort per the reproduction guide.** The saved Spark statistics confirm the hand train/validation counts and pass A8 parity. | Keep the ingest evidence separate from the Beijing B1/B2 run. | A5, A8, H1 |
| 2 | **Hand test, Bolivia, and weak Otsu row counts and water shares remain unverified.** Per-split ingest timing is also missing. | Record counts and timing from the existing outputs and job evidence. | A5 |
| 3 | **The Frankfort YARN run succeeded**, but executor/resource details and measured wall time still need to be recorded. | Report the actual cluster configuration rather than implying unmeasured scale benefits. | H1 |
| 4 | **Radar U-Net and Spark XGBoost weak-label results are on main.** The U-Net evaluated S2-index and Otsu labels. The fixed-budget XGBoost Otsu experiment declined as weak share increased. | The proposal calls this "the main question"; other model/training regimes may still behave differently. | D1–D5 |
| 5 | **Baselines missing:** NDWI threshold, logistic regression, random forest (Spark MLlib). | Week 13 deliverable in the proposal. | C2–C4 |
| 6 | **A6 cloud flag and local B3 event shares are verified for the development splits.** Regenerate optical tables and rerun optical model comparisons before reporting masked-feature scores. | The flag is a heuristic based on the training reflectance distribution. | A6, B3 |
| 7 | **B1/B2 development-set EDA is verified on the CSU Spark cluster.** B3 cloud shares and B4 Otsu label-quality comparisons were measured locally. | The proposal says EDA sets the sampling rates and clip thresholds. | B1–B4 |
| 8 | **Initial Bolivia chip dashboard implemented.** The per-chip raster viewer exists and `scripts/triage.py` writes the ranked, flagged list; the geographic overview map and showing the list in the app remain. | These complete the end-user workflow. | F1–F2, G1 |
| 9 | **U-Net weak-data comparisons and broader multi-seed model comparisons remain.** The Spark XGBoost weak-share experiment used three seeds, while its initial parameter grid used one seed per configuration. | Small validation differences should not be over-interpreted. | D1–D4, E2 |
| 10 | **Final radar U-Net scores are reported.** The handbook and any additional selected model results are pending. | Preserve the recorded validation threshold and use the saved output. | E4 |

The seed evidence in D4 supersedes the older U-Net status in row 9.

### Small inconsistencies to fix before presenting

- The proposal says 4,385 weakly labeled chips; the files hold **4,384**
  (4,160 outside Bolivia). Use 4,384.
- The proposal mentions "Von, a System One pretrained decision model" for
  triage. Nobody outside the team will know what this is. Define it in one
  sentence or drop it (step F3).
- Our IoU is **pooled over pixels**, not a mean of per-chip IoUs, so it cannot
  be compared directly with the numbers in the Sen1Floods11 paper. Say so
  whenever a number is compared with the paper.
- The U-Net figures come from the best epoch picked on the same validation
  chips they are reported on, so they run slightly high (README, "Reference
  results").

### Critical path

```mermaid
flowchart LR
  A5[A5 Spark ingest job] --> A8[A8 Check vs stand-in] --> H1[H1 Run on CSU cluster]
  A5 --> C3[C3/C4 MLlib baselines] --> E1[E1 Leave-one-event-out]
  D1[D1-D4 Weak-label runs] --> E3[E3 Pick final model]
  E1 --> E3 --> E4[E4 Final test + Bolivia] --> I1[I1 Report, slides, handbook results]
  E3 --> F1[F1 Triage list] --> G1[G1 Dashboard] --> I1
```

If time runs short, keep in this order: **A5 + H1** (the Big Data story),
**D1–D4** (the main question), **E4** (final scores), **F1** (triage), then
**G1** (dashboard). C7 (DeepLabV3+) and F3 (Von) are the first to cut.

---

## 2. Steps

### A. Data and preprocessing

#### A1 Download the dataset ✅
- **Owner:** Carter, Vance
- **Do:** `python scripts/download_data.py` (hand-labeled, 1.9 GB); add `--weak` for the weak chips (7.4 GB).
- **Output:** `~/data/sen1floods11` (or `$SEN1FLOODS11_ROOT`)
- **Done when:** `split_chips("train")` returns 252 chips and `weak_chips()` returns 4,160.
- **Proposal:** §2 Data

#### A2 Splits and held-out rules ✅
- **Do:** use the dataset's own train / valid / test split files; hold out Bolivia; never train on weak Bolivia chips; never split a chip's pixels across sets.
- **Output:** `floodmap/data.py` (`split_chips`, `weak_chips`, `HELD_OUT_SPLITS`, `valid_mask`)
- **Done when:** `pytest tests/test_data.py` passes.
- **Proposal:** §2 Data preprocessing 6

#### A3 Normalization statistics ✅
- **Do:** clip each band to its 0.1–99.9 percentile range, then standardize, with statistics from the training split only.
- **Output:** `artifacts/norm_stats.json` (rebuilt by `scripts/compute_stats.py`)
- **Done when:** the file lists `"split": "train"`.
- **Proposal:** §2 Data preprocessing 4

#### A4 Feature definitions ✅
- **Do:** VV, VH, VV−VH; 3×3 and 7×7 mean and std of VV and VH inside the chip; NDWI and MNDWI when Sentinel-2 is used.
- **Output:** `floodmap/columns.py`, `floodmap/features.py`
- **Done when:** `pytest tests/test_features.py` passes.
- **Proposal:** §2 Data preprocessing 3

#### A5 Spark ingest job: GeoTIFF chips to a Parquet pixel table 🟡
- **Owner:** Carter, Vance
- **Needs:** A1–A4
- **Current status:** [PR #2](https://github.com/carsonschmidty/cs435-flood-mapping/pull/2) merged ingest. The [reproduction guide](REPRODUCING_PARQUET.md) reports hand and weak Otsu HDFS outputs (4.1 GB and 43.9 GB logical). Leo's saved Spark statistics confirm 57,279,257 hand train rows and 20,274,154 hand validation rows, with A8 parity verified from those artifacts. Record test, Bolivia, and weak Otsu row counts and water shares, and per-split ingest timing, to close A5. The reported end-to-end duration includes download and transfer. The S2-index table remains optional.
- **Do:**
  1. Build a Spark DataFrame from the hand-labeled split CSVs and HDFS GeoTIFF paths. Move every Bolivia chip into the held-out split. Enumerate weak chips from HDFS and exclude Bolivia.
  2. Use Spark's `binaryFile` reader and `mapInPandas` to read each chip's rasters on an executor, call `floodmap.features.pixel_features`, apply `floodmap.data.valid_mask`, and yield the columns in `floodmap/columns.py`. Texture features stay within each chip. Weak labels can be selected as Otsu or S2-index; their outputs are separate.
  3. Write Parquet partitioned by `event`, one output folder per split.
  4. Ship `floodmap` to the executors (`--py-files` or an installed package); load normalization statistics on the driver and serialize them with the worker function.
  5. Log row counts, water share, and wall time per split.
- **Output:** `scripts/spark_ingest.py`; hand Parquet tables for train, valid, test, and Bolivia, plus `weak_otsu` and/or `weak_s2index`.
- **Done when:** record row counts for every output, verify the hand train count against `export_pixel_table.py --split train` (57.3M rows), and complete A8 parity checks. Generate `weak_s2index` only if comparing both weak-label sources.
- **Proposal:** §2 Data integration, Data preprocessing 1

#### A6 Sentinel-2 cloud flag ✅
- **Owner:** Carter, Vance
- **Needs:** A5
- **Current status:** The flag masks optical indices and is emitted by both pixel-table writers. The [B3 report](EDA.md#b3-sentinel-2-cloud-flag) records the training cutoffs and per-event train/validation shares. Checks covered synthetic rasters and local/worker output parity. Optical inputs were downloaded locally and no cluster table was regenerated.
- **Do:** flag a pixel as cloud when it is bright in the visible bands and/or high in the cirrus band (B10). Pick the cut-offs from the EDA (B3) and write them down with the reason. Set `ndwi` and `mndwi` to missing on flagged pixels. Add a `cloud` column.
- **Output:** a function in `floodmap/features.py` with a test; the `cloud` column in the pixel table.
- **Done when:** a test shows a bright synthetic pixel is flagged and its optical features are NaN; the share of flagged pixels per event is reported.
- **Proposal:** §2 Data preprocessing 2

#### A7 Event metadata and chip locations ✅
- **Owner:** Carter, Vance
- **Needs:** A1
- **Current status:** Merged in [PR #3](https://github.com/carsonschmidty/cs435-flood-mapping/pull/3). A fresh run rebuilt all 446 committed rows byte for byte (252 train, 89 valid, 90 test, 15 Bolivia). `date` is the Sentinel-1 date and `s2_date` is also kept. All 30 Mekong chips match the metadata event named Cambodia by footprint. Colombia has no hand-labeled chips.
- **Do:** read the event names and dates from the dataset's metadata GeoJSON; read each chip's centre (longitude, latitude) from its GeoTIFF bounds with rasterio. Write one small table.
- **Output:** `floodmap/locations.py`, `scripts/chip_metadata.py`, and `artifacts/chips.csv` with `chip_id, event, date, lon, lat` plus `split, s2_date, metadata_location, metadata_match`.
- **Done when:** every hand-labeled chip has a location; the dashboard (G1) can plot them. `pytest tests/test_locations.py` passes.
- **Proposal:** §2 Data integration, Visualization

#### A8 Check the Spark table against the stand-in ✅
- **Needs:** A5
- **Current status:** Merged in [PR #7](https://github.com/carsonschmidty/cs435-flood-mapping/pull/7). The comparator passed with Leo's [Spark artifact at `450055c`](https://github.com/carsonschmidty/cs435-flood-mapping/blob/450055c/artifacts/a8/spark_pixel_stats.json). Train and validation row/water counts match exactly, and all recorded per-event feature means match. The Spark artifact reports zero bad labels, duplicate pixel keys, null keys, and schema problems. This parity check covers the original radar tables.
- **Do:** for the train and valid splits, compare the Spark table with the `export_pixel_table.py` table on row count, water count, and the mean of every feature column per event.
- **Output:** a short script or notebook and its printed result.
- **Done when:** counts match exactly and feature means agree to 1e-4.
- **Proposal:** §2 ("each step can be rerun")

### B. Exploratory data analysis

Use Spark for distributed aggregation, then plot the small result with
matplotlib under `figures/eda/`. B1/B2 read source GeoTIFFs from HDFS because
the A5 pixel table omits invalid pixels and clips backscatter. The
[EDA run record](EDA.md#verified-standalone-run) links the resulting tables,
provenance, logs, and local parity checks.

#### B1 Water share and no-data rate per event ✅ (train/validation)
- **Done:** one bar chart per measure and CSVs covering all 10 train/validation
  events. The original 11-event target includes Bolivia, which remains
  reserved for E4. Add its descriptive summary after final scoring.
- **Verification:** [PR #6](https://github.com/carsonschmidty/cs435-flood-mapping/pull/6)
  records smoke app `app-20261202235742-0014` and full app
  `app-20261202235809-0015`. The standalone Spark output matches the committed local
  reference for all 341 chips, including all-invalid chips.

#### B2 VV and VH distributions for water and not water ✅
- **Done when:** overlaid histograms for each band show how well a single threshold separates the classes. This plot explains why Otsu works at all.
- **Verification:** Spark histogram, summary, and threshold tables match the
  committed local reference. The plots regenerated from Spark outputs match
  the figures under `figures/eda/` byte for byte.

#### B3 Share of Sentinel-2 pixels flagged as cloud ✅ (local)
- **Needs:** A6
- **Done when:** a per-event table of cloud share, used to justify (or not) the optical models.
- **Evidence:** [Per-event shares](../artifacts/eda/b3_cloud_by_event.csv) cover the 10 development events.
- **Follow-up:** The rates describe heuristic flags. Cloud-label accuracy has no reference annotations here. Cluster generation of masked optical tables and validation scores from retrained optical models remain pending.

#### B4 How noisy are the weak labels? ✅
- **Needs:** A1
- **Done:** `scripts/score_otsu.py` compares dataset Otsu masks with hand labels on train and validation. The [per-event CSV](../artifacts/eda/b4_otsu_by_event.csv) reports IoU, precision, recall, and confusion counts for all 10 development events in each split. [B4 notes](EDA.md#b4-otsu-weak-label-quality) record the independent raster check and split-level results. Test and Bolivia remain reserved.
- **Proposal:** §2 Exploratory data analysis

### C. Candidate models (screening on validation chips)

Every candidate writes `results/<run>/metrics.json` and `chips_valid.csv`
through `floodmap.metrics`, so `scripts/compare_models.py` lists it.

#### C1 Otsu threshold reference ✅
- `python scripts/score_otsu.py` → validation IoU 0.507.

#### C2 NDWI threshold baseline ⬜
- **Owner:** Carson, Leo
- **Do:** predict water where NDWI is above a cut-off; treat NDWI rescaled to [0, 1] as the probability so the threshold sweep in `floodmap.metrics` picks the cut-off on validation.
- **Output:** `scripts/score_ndwi.py`
- **Done when:** a row appears in `compare_models.py` output.

#### C3 Logistic regression on Spark MLlib ⬜
- **Owner:** Carson, Leo
- **Needs:** A5 (or the stand-in tables from `export_pixel_table.py`)
- **Do:** copy `scripts/train_xgboost_spark.py`, swap the model for `pyspark.ml.classification.LogisticRegression` in a `Pipeline` with `VectorAssembler` and `StandardScaler`. Reuse its `sample` and `score` functions unchanged.
- **Done when:** a validation row in `compare_models.py`, and a leave-one-event-out result.

#### C4 Random forest on Spark MLlib ⬜
- **Owner:** Vance, assigned in [issue #10](https://github.com/carsonschmidty/cs435-flood-mapping/issues/10). The branch has no unique implementation commits at the audit revision.
- Same as C3 with `RandomForestClassifier` (no scaler needed).

#### C5 XGBoost 🟡
- Single-machine and Spark implementations exist; local validation IoU is 0.606 (radar) and 0.829 (radar + optical), agreeing within 0.001.
- The Spark trainer supports controlled hand/weak source sampling, XGBoost parameter overrides, and explicit final scoring with optional per-pixel Bolivia predictions. Cluster baseline tuning and the fixed-budget Otsu weak-data sensitivity experiment are complete; final test/Bolivia scoring remains for E4. See `docs/XGBOOST_EXPERIMENTS.md`.

#### C6 U-Net ✅
- Validation IoU 0.655 (radar) and 0.854 (radar + optical).

#### C7 DeepLabV3+ ❓ (cut first if short on time)
- **Do:** `torchvision.models.segmentation` or `segmentation_models_pytorch`, first conv changed to 2 or 15 input channels, trained with the same loss, crops and scoring as `scripts/train_unet.py`.
- **Done when:** a row in `compare_models.py`.

#### C8 Screening table ✅
- `python scripts/compare_models.py` prints every run as Markdown.

### D. The main question: do the weakly labeled chips help?

Run each configuration with **3 seeds** (`--seed 0 1 2`) and report mean ± spread,
because one-run differences under about 0.02 IoU are noise.

| Step | Command | Status |
|---|---|---|
| D1 Hand + weak every epoch | `python scripts/train_unet.py --train-on both --out results/unet_s1_both` | ✅ |
| D2 Weak only, then fine-tune on hand | `train_unet.py --train-on weak --weak-per-epoch 0 --out results/unet_s1_weak` then `train_unet.py --init results/unet_s1_weak/best.pt --lr 3e-4 --epochs 20 --out results/unet_s1_ft` | ⬜ |
| D3 Weak label source | repeat D1 with `--weak-labels otsu` and `--weak-labels s2index` | ✅ |
| D4 Seeds | 3 seeds for the hand-only baseline and the best of D1–D3 | ✅ |
| D5 Spark XGBoost weak-data sensitivity | fixed 5M-row budget; weak share 0%, 25%, 50%, 75%, 100%; 3 seeds | ✅ |

- **Needs:** A1 with `--weak`; a Spark/XGBoost environment for D5; a GPU for D1–D4.
- **Done when:** report validation IoU, precision, recall and event breakdown across seeds. D5 uses a fixed total row budget and class mix to isolate weak-source proportion; Bolivia remains reserved for the selected final model. The Spark XGBoost D5 pooled and per-event results are recorded in `docs/XGBOOST_EXPERIMENTS.md`; The U-Net D1/D3/D4 results are in [RESULTS.md](RESULTS.md). D2 pretraining followed by fine-tuning has no recorded result.
- **Proposal:** §2 Candidate models ("This will be the main question")

### E. Model selection and final scoring

#### E1 Leave-one-event-out cross-validation for the Spark models 🟡
- Code exists (`--leave-one-event-out`). Run it for XGBoost, C3 and C4; report the mean IoU and the per-event table.

#### E2 Tune the finalists on validation 🟡
- Choose finalists by validation IoU. The Spark XGBoost grid (depth 4/6/8, learning rate 0.05/0.1 at 400 rounds) and the 200/400/800-round comparison are complete. Depth 8, learning rate 0.05, 400 rounds were fixed for the weak-data experiment. Results are in `docs/XGBOOST_EXPERIMENTS.md`.
- U-Net tuning remains separate: learning rate, `--pos-weight`, and `--base-channels`; use 3 seeds for final comparisons.

#### E3 Choose the final model 🟡
- **Evidence:** [PR #11](https://github.com/carsonschmidty/cs435-flood-mapping/pull/11) records the chosen radar-only U-Net trained with added S2-index weak supervision. [PR #12](https://github.com/carsonschmidty/cs435-flood-mapping/pull/12) describes a separate hand-only radar U-Net for the dashboard comparison. Keep those model variants distinct and confirm the final XGBoost configuration with Leo.
- Write down which model, which inputs (radar only or radar + optical), and why, in `docs/DECISIONS.md` or the handbook's decision log. Radar only is the honest choice for a flood product, because clouds hide optical imagery during floods.

#### E4 Score test and Bolivia once 🟡
- **Test baseline:** [Common test-set comparison](RESULTS.md#common-test-set-comparison) verifies Otsu IoU 0.5545 and published U-Net IoU 0.6822 on the same 90 chips and 20,443,959 valid pixels. Final XGBoost test artifacts remain pending.
- **Evidence:** [RESULTS.md](RESULTS.md#final-scores-on-the-test-chips-and-bolivia) reports the selected U-Net at validation threshold 0.30, with test IoU 0.682 and Bolivia IoU 0.675. Use its [saved release](https://github.com/carsonschmidty/cs435-flood-mapping/releases/tag/weights-unet-s1-final) for verification.
- Run any remaining selected model once after E3. For Spark XGBoost, use `scripts/train_xgboost_spark.py --final` with the validation-selected configuration and `--bolivia-predictions` to save per-pixel predictions for the dashboard. Do not re-tune afterwards.
- **Done when:** test IoU, Bolivia IoU, per-event table, and flooded-area error are copied into the handbook's results section.
- **Artifact verification:** [Saved check](../artifacts/evaluation/unet_s1_final_check.json) confirms all 89 validation, 90 test, and 15 Bolivia chips and the reused 0.30 threshold from the release. Flood-area MAE is 0.02942 on test and 0.02977 on Bolivia, averaged over chips with valid pixels. These values come from saved chip tables.
- **Check saved outputs:** `python -m scripts.check_run_artifacts results/unet_final --final` reads only the split manifests, `metrics.json`, and chip CSVs. It checks split membership, duplicate chips, threshold reuse, and confusion totals, and derives flood-area MAE over chips with valid pixels. An omitted chip is listed for review because Spark may omit entirely invalid chips. This checks the saved evidence without loading a checkpoint or recomputing predictions.

### F. Triage

#### F1 Ranked triage list ✅
- **Needs:** E3
- **Do:** from `chips_*.csv`, rank chips by `pred_flood_frac`; flag for review the chips whose `mean_entropy` is in the top 10–20%. Write the cut-off down.
- **Output:** `scripts/triage.py` → `results/<run>/triage_<split>.csv` and `triage.json` (logic in `floodmap/triage.py`). The flagged share is 15%; the cut-offs are in `triage.json` and in [RESULTS.md](RESULTS.md#triage-list).
- **Done when:** the list exists for validation and, after E4, for test and Bolivia. Done for the final radar U-Net from its saved chip tables; run the same command on the XGBoost run folder for its list.

#### F2 Is the triage any good? ✅
- `flood_area_mae_at_best_threshold` already exists. `scripts/triage.py` adds the rank correlation between predicted and true flooded area, "of the 10 most flooded chips, how many are in our top 10", and the area error on flagged against unflagged chips. For the final radar U-Net: rank correlation 0.82 on test and 0.92 on Bolivia, 9 of the 10 most flooded test chips found. See [RESULTS.md](RESULTS.md#triage-list).

#### F3 "Von" triage model ❓ (stretch)
- Team: define it in one sentence or drop it before the presentation.

### G. Dashboard

#### G1 Streamlit dashboard 🟡
- **Needs:** A7, F1
- **Do:** The initial app in `scripts/visualization/app.py` selects a Bolivia chip and displays its S1 image with selectable Otsu, model, and reference overlays from saved outputs. Remaining work: map chip centres coloured by predicted flooded area and show the triage table with flagged chips (`triage_bolivia.csv` from F1). `scripts/visualization/stage_bolivia_data.py` stages the source rasters; see `docs/VISUALIZATION.md`.
- **Done when:** `streamlit run app.py` works on a laptop with the results folder and the hand-labeled data.
- **Proposal:** §2 Visualization

### H. Cluster

#### H1 Run on the CSU lab cluster ⬜
- **Needs:** A5
- **Do:** run A5 and `train_xgboost_spark.py` on the lab Spark cluster. Record executors, cores, memory, wall time, and the size of the input and output on disk. Compare wall time with local mode.
- **Done when:** a small table of those numbers is in the handbook.

### I. Deliverables

#### I1 Report, slides, demo, handbook results ⬜
- **Needs:** E4, F1, G1, H1
- **Do:** fill every `RESULTS-TBD` marker in [PRESENTER_HANDBOOK.md](PRESENTER_HANDBOOK.md); rehearse the Q&A drill in it; record a backup video of the demo.
