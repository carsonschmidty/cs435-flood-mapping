# Roadmap: the proposal as steps

This file turns the project proposal ("Large-Scale Flood Mapping Using
Satellite Imagery and Machine Learning") into steps that a person or a coding
agent can pick up and finish without asking anyone. Every step has the same
fields, so it can be read top to bottom or searched by ID.

Updated December 4, 2026; reviewed against checkout HEAD `5488897`.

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
- Working models: Otsu reference, XGBoost on one machine and Spark (including
  controlled hand/weak sampling), and U-Net on radar-only and radar-plus-
  optical inputs. Validation experiments are in the model-specific experiment
  docs; selected final-model results are in `docs/RESULTS.md`.
- Dataset-independent tests are in `tests/`; run them in the project
  environment. XGBoost's OpenMP requirement on macOS is noted in the README.

### Proposal status: completed work and remaining gaps

| # | Status | Why it matters | Step |
|---|---|---|---|
| 1 | **Spark preprocessing and A8 parity are recorded.** Saved statistics confirm hand train/validation counts and parity. | Keep ingest evidence distinct from the EDA aggregation run. | A5, A8, H1 |
| 2 | **Final hand test and Bolivia scores are reported; weak Otsu row counts/shares and per-split ingest timings are still missing.** | Close the ingest record with counts and timing, not just output sizes. | A5 |
| 3 | **Cluster runs succeeded, but the performance record is incomplete.** The reproduction and experiment guides document run configurations and output sizes; a measured wall-time comparison is still missing. | Report measured scale behavior rather than implying it. | H1 |
| 4 | **U-Net and Spark XGBoost weak-label experiments are documented.** U-Net results compare Otsu and S2-index labels; XGBoost results include both label sources and select 25% S2-index replacement by validation IoU. | The proposal's main question is answered for the tested settings; untested training regimes remain open. | D1–D5, E2 |
| 5 | **Baselines missing:** logistic regression (dropped) and random forest (Spark MLlib, not scored). The NDWI threshold baseline is scored on validation. | Week 13 deliverable in the proposal. | C2–C4 |
| 6 | **A6 cloud flag and B3 event shares are verified for the development splits.** Optical model scores have not been rerun with the mask. | The flag is a heuristic based on the training reflectance distribution. | A6, B3 |
| 7 | **B1/B2 development-set EDA is verified with Spark; B3 and B4 results are recorded from single-machine analysis.** Bolivia's post-final descriptive B1 summary remains to be added. | Record the held-out event descriptively without using it to revise the selected models. | B1–B4 |
| 8 | **The Bolivia chip viewer is implemented and intentionally shows one overlay at a time.** `scripts/triage.py` writes the ranked, flagged triage list; the app's triage page shows that list, a map of chip centres and a side-by-side chip view. | These are remaining dashboard and end-user workflow features; multi-overlay display is out of scope. | F1–F2, G1 |
| 9 | **The core weak-label comparisons are complete, but not every configuration is multi-seed.** U-Net's selected hand-only and hand-plus-1,008 settings have six seeds; XGBoost weak-share runs have three, while its initial parameter grid used one seed per setting. | Keep the differing replication levels visible when comparing small IoU differences. | D1–D5, E2 |
| 10 | **Selected-model, weak-label, and triage results are in `RESULTS.md` and the presenter handbook.** Remaining handbook placeholders cover incomplete work such as MLlib baselines, leave-one-event-out evaluation, and measured cluster timing. | Complete the presentation materials without implying unrun work. | E4, I1 |

### Small inconsistencies to fix before presenting

- The proposal says 4,385 weakly labeled chips; the files hold **4,384**
  (4,160 outside Bolivia). Use 4,384.
- The proposal mentions "Von, a System One pretrained decision model" for
  triage. Nobody outside the team will know what this is. Define it in one
  sentence or drop it (step F3).
- Our IoU is **pooled over pixels**, not a mean of per-chip IoUs, so it cannot
  be compared directly with the numbers in the Sen1Floods11 paper. Say so
  whenever a number is compared with the paper.
- U-Net best-epoch and threshold choices use the same validation chips on
  which those validation scores are reported, so the scores are optimistic
  (see `UNET_EXPERIMENTS.md` and `RESULTS.md`).

### Remaining-work dependencies

```mermaid
flowchart LR
  A5[A5 Close ingest counts] --> H1[H1 Record cluster benchmark]
  C3[C3/C4 MLlib baselines] --> E1[E1 Leave-one-event-out]
  E3[E3 Final models selected done] --> E4[E4 Test and Bolivia scores done]
  E4 --> F1[F1 Triage list] --> G1[G1 Dashboard follow-ups] --> I1[I1 Handbook and demo]
  H1 --> I1
  E4 --> I1
```

Final model selection and scoring are complete. Prioritize documenting the
remaining cluster measurements and completing the triage/dashboard workflow;
the additional MLlib baselines, weak-only fine-tuning, and C7/F3 stretch items
can be explicitly deferred if time is limited.

---

## 2. Steps

### A. Data and preprocessing

#### A1 Download the dataset ✅
- **Owner:** Carter, Vance
- **Do:** `python scripts/download_data.py` (hand-labeled, 1.9 GB); add `--weak` for the weak chips (7.4 GB).
- **Output:** the dataset root selected through `$SEN1FLOODS11_ROOT`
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
- **Current status:** [PR #2](https://github.com/carsonschmidty/cs435-flood-mapping/pull/2) merged ingest. The [reproduction guide](REPRODUCING_PARQUET.md) records a run that produced hand and weak Otsu HDFS outputs (4.1 GB and 43.9 GB logical). Saved Spark statistics record 57,279,257 hand train rows and 20,274,154 hand validation rows, with A8 parity verified. Final test and Bolivia pixel counts and water shares are in [RESULTS.md](RESULTS.md), but the complete per-split ingest record still needs weak Otsu counts/shares and timing. The reported end-to-end duration includes download and transfer. The optional S2-index table was generated for the XGBoost experiments.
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
- **Current status:** The flag masks optical indices and is emitted by both pixel-table writers. The [B3 report](EDA.md#b3-sentinel-2-cloud-flag) records the training cutoffs and per-event train/validation shares. Checks covered synthetic rasters and single-machine/worker output parity. In the recorded analysis, optical inputs were downloaded for single-machine use; no cluster table was regenerated.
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
provenance, logs, and single-machine parity checks.

#### B1 Water share and no-data rate per event 🟡 (train/validation complete)
- **Done:** one bar chart per measure and CSVs covering all 10 train/validation
  events. The post-final descriptive summary for held-out Bolivia has not been
  added; do not use it to revise the selected models.
- **Verification:** [PR #6](https://github.com/carsonschmidty/cs435-flood-mapping/pull/6)
  records smoke app `app-20261202235742-0014` and full app
  `app-20261202235809-0015`. The standalone Spark output matches the committed
  reference for all 341 chips, including all-invalid chips.

#### B2 VV and VH distributions for water and not water ✅
- **Done when:** overlaid histograms for each band show how well a single threshold separates the classes. This plot explains why Otsu works at all.
- **Verification:** Spark histogram, summary, and threshold tables match the
  committed reference outputs. The plots regenerated from Spark outputs match
  the figures under `figures/eda/` byte for byte.

#### B3 Share of Sentinel-2 pixels flagged as cloud ✅ (single-machine analysis)
- **Needs:** A6
- **Done when:** a per-event table of cloud share, used to justify (or not) the optical models.
- **Evidence:** [Per-event shares](../artifacts/eda/b3_cloud_by_event.csv) cover the 10 development events.
- **Follow-up:** The rates describe heuristic flags. Cloud-label accuracy has no reference annotations here. Cluster generation of masked optical tables and validation scores from retrained optical models remain pending.

#### B4 How noisy are the weak labels? ✅
- **Needs:** A1
- **Done:** `scripts/score_otsu.py` compares dataset Otsu masks with hand labels on train and validation. The [per-event CSV](../artifacts/eda/b4_otsu_by_event.csv) reports IoU, precision, recall, and confusion counts for all 10 development events in each split. [B4 notes](EDA.md#b4-otsu-weak-label-quality) record the independent raster check and split-level results. Test and Bolivia were excluded from B4 and remain held out from model development.
- **Proposal:** §2 Exploratory data analysis

### C. Candidate models (screening on validation chips)

Every candidate writes `results/<run>/metrics.json` and `chips_valid.csv`
through `floodmap.metrics`, so `scripts/compare_models.py` lists it.

#### C1 Otsu threshold reference ✅
- `python scripts/score_otsu.py` → validation IoU 0.507.

#### C2 NDWI threshold baseline ✅
- **Owner:** Carson, Leo
- **Do:** predict water where NDWI is at or above a cut-off. The cut-off is chosen on the training split with the threshold sweep in `floodmap.metrics` and applied unchanged to validation.
- **Output:** `scripts/score_ndwi.py`
- **Result:** validation IoU 0.712 at cut-off -0.06; see `RESULTS.md`.

#### C3 Logistic regression on Spark MLlib ⬜
- **Owner:** Carson, Leo
- **Needs:** A5 (or the stand-in tables from `export_pixel_table.py`)
- **Do:** copy `scripts/train_xgboost_spark.py`, swap the model for `pyspark.ml.classification.LogisticRegression` in a `Pipeline` with `VectorAssembler` and `StandardScaler`. Reuse its `sample` and `score` functions unchanged.
- **Done when:** a validation row in `compare_models.py`, and a leave-one-event-out result.

#### C4 Random forest on Spark MLlib ⬜
- **Owner:** Vance, assigned in [issue #10](https://github.com/carsonschmidty/cs435-flood-mapping/issues/10). No implementation is present in the current checkout.
- Same as C3 with `RandomForestClassifier` (no scaler needed).

#### C5 XGBoost ✅
- Single-machine and Spark implementations exist; single-machine validation IoU is 0.606 (radar) and 0.829 (radar + optical), agreeing within 0.001.
- The Spark trainer supports controlled hand/weak source sampling, XGBoost parameter overrides, and explicit final scoring with optional per-pixel Bolivia predictions. Cluster baseline tuning and weak-data sensitivity experiments are complete; final test/Bolivia scores are documented in [RESULTS.md](RESULTS.md). See [XGBOOST_EXPERIMENTS.md](XGBOOST_EXPERIMENTS.md) for the experiment details.

#### C6 U-Net ✅
- Initial screening validation IoU was 0.655 (radar) and 0.854 (radar + optical). The selected radar-only weak-label model scored 0.672 on validation; see `RESULTS.md`.

#### C7 DeepLabV3+ ❓ (cut first if short on time)
- **Do:** `torchvision.models.segmentation` or `segmentation_models_pytorch`, first conv changed to 2 or 15 input channels, trained with the same loss, crops and scoring as `scripts/train_unet.py`.
- **Done when:** a row in `compare_models.py`.

#### C8 Screening table ✅
- `python scripts/compare_models.py` prints every run as Markdown.

### D. The main question: do the weakly labeled chips help?

Report mean ± spread for multi-seed comparisons; small validation differences
should not be over-interpreted. The U-Net hand-only and selected hand-plus-weak
settings use six seeds, while XGBoost weak-share comparisons use three. The
initial XGBoost parameter grid used one seed per configuration.

| Step | Command | Status |
|---|---|---|
| D1 Hand + weak every epoch | `python scripts/train_unet.py --train-on both --out results/unet_s1_both` | ✅ |
| D2 Weak only, then fine-tune on hand | `train_unet.py --train-on weak --weak-per-epoch 0 --out results/unet_s1_weak` then `train_unet.py --init results/unet_s1_weak/best.pt --lr 3e-4 --epochs 20 --out results/unet_s1_ft` | ⬜ |
| D3 Weak label source | repeat D1 with `--weak-labels otsu` and `--weak-labels s2index` | ✅ |
| D4 Seeds | 6 seeds for hand-only and the selected hand-plus-weak setting; 3 seeds for other weak-label settings | ✅ |
| D5 Spark XGBoost weak-data sensitivity | Otsu and S2-index weak labels; replacement and additive settings; 3 seeds | ✅ |

- **Needs:** A1 with `--weak`; a Spark/XGBoost environment for D5; a GPU is recommended for D1–D4 (CPU training is supported).
- **Done when:** report validation IoU, precision, recall and event breakdown across seeds. D5's fixed-budget comparisons isolate weak-source proportion; the XGBoost pooled and per-event results are in [XGBOOST_EXPERIMENTS.md](XGBOOST_EXPERIMENTS.md), and U-Net D1/D3/D4 results are in [UNET_EXPERIMENTS.md](UNET_EXPERIMENTS.md). Final test and Bolivia evaluation is documented in [RESULTS.md](RESULTS.md). D2 pretraining followed by fine-tuning has no recorded result.
- **Proposal:** §2 Candidate models ("This will be the main question")

### E. Model selection and final scoring

#### E1 Leave-one-event-out cross-validation for the Spark models ✅
- Run for Spark XGBoost (hand-labeled table, selected settings): mean IoU 0.480 over ten held-out events; per-event table in `RESULTS.md`. Not run for C3 (dropped) or C4 (not scored).

#### E2 Tune the finalists on validation ✅
- The selected U-Net uses S1 inputs and hand crops plus 1,008 S2-index weak crops per epoch. This setting was retained over 3,024 weak crops because it has six-seed evidence and lower cost; see `UNET_EXPERIMENTS.md`.
- The selected XGBoost uses S1 features and 25% S2-index weak-row replacement. The depth/learning-rate grid and round-count comparison are documented with the weak-share results in `XGBOOST_EXPERIMENTS.md`.

#### E3 Choose the final model ✅
- **Decision:** One final model per family is selected by validation IoU: the S1-only U-Net trained with hand labels plus 1,008 S2-index weak crops per epoch, and the S1-feature XGBoost model using 25% S2-index weak-row replacement.
- Hand-only runs remain reference baselines in their experiment reports, not additional finalists. The selection rationale and final comparison are in [RESULTS.md](RESULTS.md).

#### E4 Score test and Bolivia once ✅
- **Test baseline:** [Common test-set comparison](RESULTS.md#common-test-set-comparison) compares Otsu and the selected U-Net and XGBoost models on the same test pixels.
- **Evidence:** [RESULTS.md](RESULTS.md#final-scores-on-the-test-chips-and-bolivia) reports validation, test, and Bolivia results, including per-event test IoU and flooded-area error.
- Final scoring is complete. Do not re-tune either model using the held-out results; the presenter handbook handoff is tracked in I1.
- **Done when:** selected-model test and Bolivia metrics, per-event results, and Otsu comparison are documented in `RESULTS.md`.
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

#### G1 Streamlit dashboard ✅
- **Needs:** A7, F1
- **Do:** The app in `scripts/visualization/app.py` selects a Bolivia chip and displays its S1 image with one selected Otsu, model, or reference overlay, either as one image or side by side with the plain radar image and the hand labels. The triage page (`scripts/visualization/pages/1_Triage_list.py`) shows the ranked triage list with flagged chips, a map of chip centres coloured by predicted flooded share, and a side-by-side view of the selected chip. `scripts/visualization/stage_bolivia_data.py` stages source rasters; see `docs/VISUALIZATION.md`.
- **Done when:** `streamlit run scripts/visualization/app.py` works with the required staged rasters and any prediction tables selected for display.
- **Proposal:** §2 Visualization

### H. Cluster

#### H1 Record performance for CSU lab-cluster runs 🟡
- **Needs:** A5
- **Current status:** Spark ingestion and Spark XGBoost runs have been completed through CSU lab cluster infrastructure. The reproduction and experiment guides record example executor configurations and generated output sizes; a measured wall-time comparison with single-machine mode is still missing.
- **Do:** record the actual executor allocation, memory, wall time, and input/output sizes for representative runs. Distinguish download/transfer time from Spark processing time.
- **Done when:** the recorded cluster measurements and any unavailable comparison are summarized in the handbook without claiming unmeasured speedups.

### I. Deliverables

#### I1 Report, slides, demo, handbook results 🟡
- **Needs:** E4, F1, G1, H1
- **Current status:** Final-model, weak-label, and triage results are consolidated in `RESULTS.md` and summarized in the presenter handbook. Remaining `RESULTS-TBD` markers are for incomplete work, including unrun baselines, leave-one-event-out evaluation, and cluster measurements.
- **Do:** copy completed final and experiment results into [PRESENTER_HANDBOOK.md](PRESENTER_HANDBOOK.md), clearly label unrun work rather than inventing results, rehearse the Q&A, and record a backup demo video.
