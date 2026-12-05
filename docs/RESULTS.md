# Results

This document consolidates the selected models' final validation, test, and
Bolivia evaluations, including the shared Otsu baseline and cross-model
comparisons. Training experiments and weak-label sensitivity studies are in
[UNET_EXPERIMENTS.md](./UNET_EXPERIMENTS.md) and
[XGBOOST_EXPERIMENTS.md](./XGBOOST_EXPERIMENTS.md).

Model choices are made on validation chips. The held-out test chips and
Bolivia are scored after model selection; neither is used to tune thresholds
or choose configurations. There is one selected final model per model family:
the U-Net with S2-index weak crops and the XGBoost model with 25% S2-index
weak rows. Hand-only runs are reference baselines, not additional finalists,
and are omitted from the combined final-model table.

## Final scores on the test chips and Bolivia

Each chosen model is trained once more with `--final` and scored on the held-out
chips at its validation threshold. Do not change a model listed here on the
strength of these numbers.

### Selected final U-Net, Sentinel-1 only

```bash
python scripts/train_unet.py --seed 0 --train-on both --weak-labels s2index --weak-per-epoch 1008 \
    --final --out results/unet_final --bolivia-predictions predictions/bolivia_unet
```

This records the original one-time final evaluation, not the dashboard setup.
Do not rerun `--final` to stage the dashboard; use the released prediction
table as described in [VISUALIZATION.md](./VISUALIZATION.md).

Run with the code at commit `ea0e130`. Seed 0 is the default, not the best of
the six. The run reproduces the seed-0 validation run exactly (IoU 0.672 at
threshold 0.30, best epoch 32), so the model scored here is the one that was
chosen.

| Split | Chips | Scored pixels | Water | IoU | Precision | Recall |
|---|---|---|---|---|---|---|
| Validation | 89 | 20.3 million | 11.0% | 0.672 | 0.811 | 0.797 |
| Test | 90 | 20.4 million | 12.3% | 0.682 | 0.812 | 0.810 |
| Bolivia | 15 | 2.8 million | 16.0% | 0.675 | 0.848 | 0.767 |

- The test score is no lower than the validation score, so choosing the
  epoch and threshold on validation did not flatter the model.
- Bolivia is a flood the model never saw, in training or in the weak chips,
  and it scores about the same as the events it did see.

Test IoU by event:

| Event | IoU | Precision | Recall |
|---|---|---|---|
| Nigeria | 0.887 | 0.905 | 0.979 |
| Mekong | 0.854 | 0.898 | 0.947 |
| Sri-Lanka | 0.832 | 0.880 | 0.938 |
| Spain | 0.717 | 0.783 | 0.895 |
| India | 0.708 | 0.850 | 0.810 |
| Paraguay | 0.671 | 0.771 | 0.838 |
| Ghana | 0.589 | 0.880 | 0.640 |
| USA | 0.560 | 0.642 | 0.813 |
| Somalia | 0.484 | 0.676 | 0.630 |
| Pakistan | 0.281 | 0.543 | 0.368 |

Events differ a lot, and an event's test and validation chips can disagree
(Sri-Lanka 0.832 here against 0.644 on validation, Pakistan 0.281 against
0.504), because each event has only a few chips per split.

The run also wrote the Bolivia prediction table (2,824,434 rows, 19 MB; IoU
computed from the table is the same 0.675) and `chips_bolivia.csv`, one row per
chip with true and predicted flooded area, IoU and mean uncertainty, which is
what the dashboard's triage list needs.

### Common test-set comparison

The comparison uses the 90 official Sen1Floods11 v1.1 hand-labeled test
chips. The test manifest SHA-256 is
`8b598c9438042f3ed8aed4484268387fae1aa5b660882e1c5b4c1218eba63d67`.
All models use the same 20,443,959 valid pixels (hand label 0 or 1 and both
radar bands finite). Water IoU, precision, and recall use pooled pixel counts.
Flooded-area error is the mean absolute difference in non-permanent-water
flood fractions per chip, over the 88 chips with valid pixels, expressed in
percentage points.

| Test model | IoU | Precision | Recall | Flooded-area error (pp) | Provenance |
|---|---:|---:|---:|---:|---|
| Dataset S1 Otsu | 0.5545 | 0.6820 | 0.7478 | 6.19 | Fixed `S1OtsuLabelHand` mask. No training or threshold selection. |
| Selected final S1 U-Net | 0.6822 | 0.8118 | 0.8104 | 2.94 | PR #11 and `weights-unet-s1-final` release. Hand labels plus 1,008 S2-index weak crops per epoch, S1 inputs, seed 0, epoch 32, validation threshold 0.30. |
| Selected final Spark XGBoost | 0.6378 | 0.8114 | 0.7488 | 3.68 | `results/xgb_final_s2index_replace25_s0`; S1 features, 5M total rows (25% S2-index weak labels), seed 0, validation threshold 0.80. |

The final U-Net carries forward all hand crops plus 1,008 S2-index weak crops
per epoch. The 3,024-crop setting had a mean validation IoU 0.001 higher, but
that estimate came from three seeds rather than six and required three times
as many weak crops per epoch; the 1,008-crop setting was retained for final
evaluation. See [UNET_EXPERIMENTS.md](./UNET_EXPERIMENTS.md) for the full
validation comparison.

The final XGBoost setting is the 25% S2-index replacement selected by the
validation experiment. The final model refit scored 0.606562 on validation
and used threshold 0.80 for the held-out evaluations; the experiment and
selection comparison are in [XGBOOST_EXPERIMENTS.md](./XGBOOST_EXPERIMENTS.md).
Hand-only configurations remain reference baselines in their respective
experiment files and are not additional final models here.

### Selected final XGBoost split results

| Split | Chips | Scored pixels | Threshold | IoU | Precision | Recall | Flooded-area MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 86 | 20,274,154 | 0.80 | 0.6066 | 0.8018 | 0.7136 | 3.39 |
| Test | 88 | 20,443,959 | 0.80 | 0.6378 | 0.8114 | 0.7488 | 3.68 |
| Bolivia | 15 | 2,824,434 | 0.80 | 0.5934 | 0.8882 | 0.6414 | 4.80 |

Test IoU by event for the selected XGBoost model:

| Event | IoU | Precision | Recall |
|---|---:|---:|---:|
| Ghana | 0.494 | 0.878 | 0.531 |
| India | 0.692 | 0.881 | 0.763 |
| Mekong | 0.834 | 0.941 | 0.879 |
| Nigeria | 0.862 | 0.933 | 0.919 |
| Pakistan | 0.158 | 0.321 | 0.238 |
| Paraguay | 0.582 | 0.686 | 0.793 |
| Somalia | 0.333 | 0.679 | 0.395 |
| Spain | 0.722 | 0.834 | 0.843 |
| Sri-Lanka | 0.871 | 0.959 | 0.905 |
| USA | 0.509 | 0.563 | 0.840 |

The recorded final Bolivia export contains 3,525,956 predictions across all
15 radar-valid chips; its full-coverage prediction IoU matches the scored
Bolivia result. In the recorded dashboard setup, this export was used and a
hand-only XGBoost export was preserved as
`data/floodmap-dashboard/bolivia/predictions/xgboost_hand_only`. These generated
prediction folders are not included in the repository and may need to be
restaged for another setup.
The selected model's `model.json` SHA-256 is
`ba591033e113ba1a2990a2ab25fc50291000647bdba9af8dba22e154941dc3fe`.

### Obtain and reproduce the Otsu test baseline

The official hand-data download includes the `S1OtsuLabelHand` masks for all
splits, including test. From the project root, fetch the metadata and
hand-labeled data without the unused hand Sentinel-2 imagery:

```bash
DATA_ROOT="$HOME/data/sen1floods11"
python scripts/download_data.py --root "$DATA_ROOT" --no-s2
python -m scripts.score_otsu --root "$DATA_ROOT" --test --out results/otsu_test
```

The downloader skips files already present with their expected size. The
baseline treats Otsu no-data as dry within the hand/radar valid mask.
The [saved baseline](../artifacts/evaluation/otsu_test/) contains the
standard metrics and chip files plus a per-event CSV. The pooled Otsu
confusion counts are TP 1,880,644, FP 876,827, FN 634,364, and TN 17,052,124.
An independent GeoTIFF pass reproduced the counts for every event and
matched both runs' valid, reference-water, and reference-flood counts
chip by chip.

**Verify U-Net.** The release archive's SHA-256 is recorded in the
[prior artifact check](../artifacts/evaluation/unet_s1_final_check.json).
Its `best.pt` has SHA-256
`133add13ea8441b7b44ffb2de8c5ee7afe191dd96440aec30833b36f2b8f98e0`
and embeds the same 0.30 threshold as the saved validation and test JSON.
The release includes per-chip test summaries and a Bolivia pixel table.
Test pixel predictions are absent from that release. Test confusion counts
can be reconstructed from each saved chip's full-precision IoU and water
counts, then summed by event. This check matched every saved event count
and the pooled totals without running either model.

The hand-only U-Net remains a separate dashboard comparison; the selected
dashboard U-Net uses S2-index weak labels as training targets and Sentinel-1
as its only input.

## NDWI threshold baseline (validation only)

```bash
python scripts/score_ndwi.py
```

The optical counterpart of the Otsu reference: a pixel is water where NDWI
(Sentinel-2 B3 and B8) is at or above one cutoff. Nothing is trained. The
cutoff is chosen on the training split and applied unchanged to validation.
The same 20,274,154 valid validation pixels are scored as for every
other model; 651 of them have no NDWI (both bands zero) and count
as dry. No cloud mask is applied. Test and Bolivia were not scored.

| Cutoff | NDWI | Validation IoU | Precision | Recall | Flooded-area error (pp) |
|---|---:|---:|---:|---:|---:|
| Best on the training split | -0.06 | 0.712 | 0.859 | 0.807 | 2.73 |
| Conventional | +0.00 | 0.672 | 0.932 | 0.707 | 2.97 |
| Best on validation | -0.07 | 0.716 | 0.838 | 0.830 | 2.82 |

- With no training, the optical threshold scores above every Sentinel-1 model
  on validation (best 0.672), and below the two learned models that take
  Sentinel-2 input (0.829 and 0.854).
- It needs cloud-free optical imagery, so it is a reference for the optical
  runs and not a candidate for the radar-only final model.
- Saved outputs: `artifacts/evaluation/ndwi_baseline/`.

## Leave-one-event-out cross-validation (Spark XGBoost)

```bash
spark-submit --master 'local[8]' --driver-memory 4g scripts/train_xgboost_spark.py \
    --train pixels/train --leave-one-event-out \
    --train-rows 5000000 --water-share 0.5 \
    --max-depth 8 --learning-rate 0.05 --rounds 400 --seed 0
```

Each fold trains on the hand-labeled training chips of nine events and is
scored on every valid pixel of the tenth, at its true class mix. One threshold
is used for all folds: 0.85, the one with the best mean IoU. The run used
the hand-labeled training table only (the weak-label tables are on the
cluster) and ran in Spark local mode on one workstation with PySpark 4.3,
in 23 minutes. It was run after the final models were chosen, so it is a
check on generalization to an unseen event, not a model-selection step.

| Held-out event | Water | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Ghana | 2.8% | 0.390 | 0.578 | 0.545 |
| India | 8.3% | 0.286 | 0.739 | 0.318 |
| Mekong | 30.0% | 0.820 | 0.952 | 0.856 |
| Nigeria | 24.0% | 0.592 | 0.965 | 0.605 |
| Pakistan | 4.0% | 0.307 | 0.341 | 0.753 |
| Paraguay | 8.0% | 0.569 | 0.821 | 0.649 |
| Somalia | 7.4% | 0.199 | 0.304 | 0.366 |
| Spain | 8.3% | 0.692 | 0.766 | 0.877 |
| Sri-Lanka | 10.9% | 0.444 | 0.920 | 0.462 |
| USA | 5.6% | 0.498 | 0.608 | 0.734 |
| **Mean over events** | | **0.480** | | |
| Pooled over all folds | | 0.535 | | |

- Mean IoU with the threshold left at 0.5 is 0.412.
- Pooled over all folds the IoU is 0.535, against 0.606 pooled on the
  validation chips, whose events the model trained on.
- Each fold is scored on that event's training chips, so the rows are not
  comparable chip for chip with the per-event test scores above.
- Saved output: `artifacts/evaluation/xgboost_leave_one_event_out.json`.

## Triage list

The triage list ranks chips by the share of their valid pixels the model
predicts as flooded (water outside JRC permanent water), so the worst-hit
chips come first. The 15% of chips with the highest mean prediction entropy
are flagged for a person to review. The 15% was fixed before any held-out
chip was ranked.

```bash
python scripts/triage.py --run results/unet_final
```

This reads the `chips_<split>.csv` files a run has already written and writes
`triage_<split>.csv` and `triage.json` next to them. It loads no model and
scores nothing again. For the final Sentinel-1 U-Net:

| Split | Chips | Rank correlation | Most flooded found | Flagged | Area error, flagged | Area error, others |
|---|---|---|---|---|---|---|
| Validation | 86 | 0.833 | 9 of 10 | 13 | 7.0 pp | 1.7 pp |
| Test | 88 | 0.821 | 9 of 10 | 13 | 11.2 pp | 1.5 pp |
| Bolivia | 15 | 0.918 | 10 of 10 | 2 | 6.2 pp | 2.5 pp |

- **Chips** leaves out the chips with no valid pixel.
- **Rank correlation** is the Spearman correlation between predicted and
  true flooded share.
- **Most flooded found** is how many of the 10 truly most flooded chips are
  in the first 10 of the list. Bolivia has only 15 chips, so its 10 of 10
  says little; its rank correlation is the better figure.
- **Area error** is the mean absolute difference between predicted and true
  flooded share, in percentage points. On the flagged chips it is 2.5 times
  (Bolivia) to 7 times (test) the error on the rest, so the review flag does
  point at the chips where the predicted area is least reliable.
- The flag's entropy cut-off is 0.179 bits on validation, 0.178 on test and
  0.314 on Bolivia. It is set per list, as a share of the chips, not as one
  fixed entropy value.
