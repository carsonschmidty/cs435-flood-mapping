# Results

Experiment results beyond the single reference runs in the README. Model
choices are made on the **validation** chips (89 chips, 20.3 million scored
pixels, 11.0% water). The test chips and Bolivia are scored once per chosen
model, in the last section, and nothing is tuned after that.

## U-Net and weak labels, Sentinel-1 only

**Question.** The dataset has 252 hand-labeled training chips and 4,160
weakly labeled ones outside Bolivia. Each weak chip ships with two automatic
label rasters, both made by the dataset's authors:

| Name here | Label raster | How it was made |
|---|---|---|
| `otsu` | `S1OtsuLabelWeak` | a threshold on the radar image |
| `s2index` | `S2IndexLabelWeak` | thresholds on Sentinel-2 water indices |

Do the weak chips help a radar-only U-Net?

**The model's input is the same in every run below: the two Sentinel-1 bands,
VV and VH.** `otsu` and `s2index` only choose which label raster a weak chip
is trained against. No Sentinel-2 imagery reaches the model; Sentinel-2 was
used by the dataset's authors to draw the `s2index` labels, and nowhere else.

**Short answer.**

1. Otsu weak labels hurt. The more of them, the lower the score.
2. S2-index weak labels can stand in for hand labels at almost the same score.
3. S2-index weak chips added on top of all the hand chips give a small gain:
   0.668 against 0.652 IoU over six seeds each.

### Setup

Every run is `scripts/train_unet.py` at its defaults (40 epochs, 256 x 256
crops, batch 16) apart from the flags shown, with the code at commit
`b205c48`. A run sees 252 hand chips x `--repeats` crops per epoch, plus
`--weak-per-epoch` weak chips drawn fresh each epoch. Each setting was run
with seeds 0, 1 and 2; the two settings compared at the end also with seeds 3,
4 and 5. A run takes 2.5 to 7 minutes on one 16 GB GPU.

Columns in the tables below:

- **IoU**: water IoU pooled over the validation chips, at the best epoch and
  the threshold with the best validation IoU. Both are chosen on the chips the
  score is reported on, so these figures are a little high.
- **IoU at 0.5**: the same checkpoint at a fixed threshold of 0.5.
- **Last 10 epochs**: mean validation IoU at 0.5 over epochs 31 to 40. It does
  not depend on picking a lucky epoch, so it is the steadier comparison.

### Replacing hand crops with weak crops

1,008 crops per epoch in every row, so only the label source changes. This
mirrors the fixed-budget weak-share experiment run for XGBoost
([XGBOOST_EXPERIMENTS.md](XGBOOST_EXPERIMENTS.md)).

| Weak share | `--repeats` | `--weak-per-epoch` |
|---|---|---|
| 0% | 4 | none (`--train-on hand`) |
| 25% | 3 | 252 |
| 50% | 2 | 504 |
| 75% | 1 | 756 |
| 100% | none (`--train-on weak`) | 1008 |

```bash
python scripts/train_unet.py --seed 0 --out results/unet_hand_s0
python scripts/train_unet.py --seed 0 --train-on both --weak-labels otsu --repeats 2 --weak-per-epoch 504 --out results/unet_otsu50_s0
python scripts/train_unet.py --seed 0 --train-on weak --weak-labels s2index --weak-per-epoch 1008 --out results/unet_s2index100_s0
```

| Setting | Runs | IoU, mean | SD | Lowest to highest | Precision | Recall | IoU at 0.5 | Last 10 epochs |
|---|---|---|---|---|---|---|---|---|
| Hand only | 6 | 0.652 | 0.005 | 0.645 to 0.658 | 0.800 | 0.779 | 0.648 | 0.624 |
| 25% Otsu | 3 | 0.636 | 0.003 | 0.633 to 0.638 | 0.797 | 0.759 | 0.632 | 0.614 |
| 50% Otsu | 3 | 0.604 | 0.003 | 0.602 to 0.607 | 0.786 | 0.723 | 0.602 | 0.591 |
| 75% Otsu | 3 | 0.572 | 0.004 | 0.568 to 0.575 | 0.749 | 0.709 | 0.570 | 0.557 |
| 100% Otsu | 3 | 0.562 | 0.004 | 0.557 to 0.565 | 0.748 | 0.693 | 0.559 | 0.538 |
| 25% S2-index | 3 | 0.646 | 0.002 | 0.643 to 0.648 | 0.782 | 0.789 | 0.642 | 0.619 |
| 50% S2-index | 3 | 0.645 | 0.007 | 0.637 to 0.649 | 0.790 | 0.778 | 0.639 | 0.620 |
| 75% S2-index | 3 | 0.649 | 0.012 | 0.635 to 0.659 | 0.784 | 0.790 | 0.640 | 0.619 |
| 100% S2-index | 3 | 0.644 | 0.016 | 0.633 to 0.662 | 0.782 | 0.785 | 0.627 | 0.600 |

- **Otsu.** IoU falls at every step, by 0.09 in all, and the order is the same
  in every seed. An Otsu label is itself a radar threshold, so a model trained
  on it learns to reproduce that threshold. Trained on Otsu labels alone the
  network still beats the labels it was taught from (0.562 against 0.507 for
  `score_otsu.py`), but hand labels are worth far more.
- **S2-index.** Every share stays within 0.008 of hand only. These labels were
  drawn from the optical image, so they tell the radar-only model something a
  radar threshold cannot. Training gets less steady as the share rises: the spread between seeds
  grows, and with no hand labels at all the last-10-epoch mean drops to 0.600.
- A model trained on S2-index labels alone still needs hand labels to pick its
  epoch and threshold, which is how the 0.644 was obtained.

### Adding weak crops to all the hand crops

All 1,008 hand crops every epoch, with S2-index weak chips on top.

```bash
python scripts/train_unet.py --seed 0 --train-on both --weak-labels s2index --weak-per-epoch 1008 --out results/unet_added1008_s0
```

| Setting | Runs | IoU, mean | SD | Lowest to highest | Precision | Recall | IoU at 0.5 | Last 10 epochs |
|---|---|---|---|---|---|---|---|---|
| Hand only | 6 | 0.652 | 0.005 | 0.645 to 0.658 | 0.800 | 0.779 | 0.648 | 0.624 |
| Hand + 1,008 weak crops | 6 | 0.668 | 0.007 | 0.659 to 0.676 | 0.805 | 0.797 | 0.657 | 0.634 |
| Hand + 3,024 weak crops | 3 | 0.669 | 0.013 | 0.656 to 0.682 | 0.804 | 0.800 | 0.660 | 0.641 |

- Each of the six hand + 1,008 runs scores above each of the six hand-only
  runs. The gain is 0.017 at the chosen epoch and threshold, 0.009 at a fixed
  threshold of 0.5 and 0.010 on the last-10-epoch mean; on that last measure
  five of six seeds improve and the runs overlap. Read it as a real gain of
  about 0.01 to 0.02.
- Three times as many weak crops does not add to it, and takes about 7 minutes
  a run against 4.
- Otsu weak chips were not repeated in this form. One earlier run of hand plus
  2,000 Otsu weak crops per epoch scored 0.601.

### By flood event

IoU per event, averaged over the runs of each setting, each run at its own
threshold.

| Event | Hand only (6 runs) | Hand + 1,008 S2-index (6 runs) | S2-index only (3 runs) | Otsu only (3 runs) |
|---|---|---|---|---|
| Ghana | 0.610 | 0.730 | 0.666 | 0.425 |
| India | 0.670 | 0.671 | 0.658 | 0.630 |
| Mekong | 0.857 | 0.861 | 0.856 | 0.833 |
| Nigeria | 0.814 | 0.833 | 0.818 | 0.665 |
| Pakistan | 0.483 | 0.490 | 0.427 | 0.361 |
| Paraguay | 0.545 | 0.542 | 0.557 | 0.538 |
| Somalia | 0.180 | 0.185 | 0.174 | 0.107 |
| Spain | 0.750 | 0.745 | 0.717 | 0.710 |
| Sri-Lanka | 0.655 | 0.625 | 0.682 | 0.643 |
| USA | 0.615 | 0.649 | 0.653 | 0.593 |

- The gain from adding weak chips is mostly Ghana (+0.12), then USA and
  Nigeria. Sri-Lanka gets worse by 0.03. The other events move by 0.01 or
  less.
- Somalia is below 0.2 under every setting. No choice of training labels
  fixes it, so those chips are worth a look on their own.
- Otsu labels cost most in Ghana, Nigeria and Pakistan.

### What follows from this

- The radar-only U-Net to carry forward is hand + 1,008 S2-index weak crops
  per epoch: `--train-on both --weak-labels s2index --weak-per-epoch 1008`.
- For any model, weak data should mean the S2-index labels. Spark XGBoost on
  the Otsu weak table declines the same way, from 0.606 validation IoU with no
  weak rows to 0.539 with only weak rows
  ([XGBOOST_EXPERIMENTS.md](XGBOOST_EXPERIMENTS.md)).
  `scripts/spark_ingest.py --splits weak --weak-labels s2index` writes the
  same radar features with the S2-index label column.
- The code trains on weak chips with Sentinel-1 only, so none of this has
  been tested for the Sentinel-1 + Sentinel-2 U-Net.
- Still open: leave-one-event-out for the U-Net.

## Final scores on the test chips and Bolivia

Each chosen model is trained once more with `--final` and scored on the held-out
chips at its validation threshold. Do not change a model listed here on the
strength of these numbers.

### U-Net, Sentinel-1 only

```bash
python scripts/train_unet.py --seed 0 --train-on both --weak-labels s2index --weak-per-epoch 1008 \
    --final --out results/unet_final --bolivia-predictions predictions/bolivia_unet
```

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
| Published final S1 U-Net | 0.6822 | 0.8118 | 0.8104 | 2.94 | PR #11 and `weights-unet-s1-final` release. Hand labels plus 1,008 S2-index weak crops per epoch, S1 inputs, seed 0, epoch 32, validation threshold 0.30. |
| Final Spark XGBoost, hand-only | 0.6357 | 0.8029 | 0.7532 | 3.70 | `results/xgb_final_bolivia_s0`; S1 features, 5M hand rows, seed 0, validation threshold 0.80. |
| Final Spark XGBoost, 25% S2-index weak | 0.6378 | 0.8114 | 0.7488 | 3.68 | `results/xgb_final_s2index_replace25_s0`; S1 features, 5M total rows (25% S2-index weak labels), seed 0, validation threshold 0.80. |

The published U-Net improves pooled test IoU over Otsu by 0.1277 and
reduces mean flooded-area error by 3.24 percentage points. The hand-only
radar U-Net described in dashboard PR #12 is a separate training protocol.
The published score does not establish its test performance. The S2-index
XGBoost setting was selected using validation only: its three-seed mean IoU
was 0.606776 versus 0.606481 for hand-only. The seed-0 final refit scored
0.606562 on validation and used threshold 0.80 for the held-out evaluations.
Its test IoU is 0.0021 higher than the saved hand-only XGBoost run, while
Bolivia IoU is nearly unchanged (0.5934 versus 0.5932). These small
differences are descriptive, not evidence of a reliable improvement; test
and Bolivia scores were not used to select the configuration.

| XGBoost split | Chips | Scored pixels | Threshold | IoU | Precision | Recall | Flooded-area MAE (pp) |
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

The final Bolivia export contains 3,525,956 predictions across all 15
radar-valid chips; its full-coverage prediction IoU matches the scored
Bolivia result. The dashboard now uses this export, and the previous hand-only
XGBoost export is preserved as `data/floodmap-dashboard/bolivia/predictions/xgboost_hand_only`.
The selected model's `model.json` SHA-256 is
`ba591033e113ba1a2990a2ab25fc50291000647bdba9af8dba22e154941dc3fe`.

**Reproduce Otsu.** Place the 90 official test `S1OtsuLabelHand` GeoTIFFs
alongside the test S1, label, and JRC rasters in the usual dataset layout.
The baseline treats Otsu no-data as dry within the hand/radar valid mask.

```bash
python -m scripts.score_otsu --test --out results/otsu_test
```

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
