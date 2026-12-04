# Presenter handbook

For the people presenting this project. You do not need to read or run any
code. After working through this handbook you should be able to explain what
the system does, how it is built, why each choice was made, and answer
questions about it.

> Selected-model, weak-label, and triage results are recorded below. Remaining
> `RESULTS-TBD` markers refer to work that has not been completed, such as the
> MLlib baselines, leave-one-event-out evaluation, and measured cluster timing;
> see [ROADMAP.md](ROADMAP.md), step I1.

## Contents

1. [How to study this](#1-how-to-study-this)
2. [The project in 60 seconds](#2-the-project-in-60-seconds)
3. [Background you need](#3-background-you-need)
4. [Architecture](#4-architecture)
5. [Decision log: what we chose and why](#5-decision-log-what-we-chose-and-why)
6. [Results](#6-results)
7. [Limitations, said before anyone asks](#7-limitations-said-before-anyone-asks)
8. [Q&A bank](#8-qa-bank)
9. [Who presents what](#9-who-presents-what)
10. [Self-check quiz](#10-self-check-quiz)
11. [Glossary](#11-glossary)
12. [Keeping this handbook current](#12-keeping-this-handbook-current)

---

## 1. How to study this

Three levels. Do them in order; each takes about an hour.

| Level | Read | You can now… |
|---|---|---|
| **1. Story** | Sections 2, 3, 4 and the glossary | explain the problem, the data and the pipeline from memory, with the diagram |
| **2. Reasons** | Section 5 and 7 | say *why* for every box in the diagram, and name what we gave up |
| **3. Defence** | Sections 6, 8, 10, then the drill below | answer any question in the bank in under 30 seconds |

### The answer formula

Every Q&A answer has four parts. Keep it to about 20 seconds.

1. **Claim.** One sentence that answers the question.
2. **Reason.** Why we did it that way.
3. **Evidence.** A number or a check ("the two versions agree within 0.001").
4. **Limit.** What it does not show, if there is one. Saying it first makes the
   answer more convincing, not less.

> *Q: Why not split the pixels randomly into train and test?*
> **Claim:** We split by whole chips, never by pixel. **Reason:** neighbouring
> pixels are nearly identical, so a pixel split would put near-copies of the
> test pixels into training. **Evidence:** the dataset's own split files are
> chip-level, and Bolivia is held out as an entire event. **Limit:** chips from
> the same event can still be in both train and test, which is why we also
> report Bolivia; leave-one-event-out is a planned additional check.

### When you do not know

- Say what you do know, then hand off: "The modelling side is Carson's; Carson,
  do you want to take the learning-rate question?"
- Never invent a number. "We did not measure that; we would do it by …" is a
  good answer.
- If a question is about a step not done yet, say so plainly and say how it
  would be done. [ROADMAP.md](ROADMAP.md) has the plan for each one.

### The drill (30 minutes, the night before)

1. One person reads random questions from section 8 aloud.
2. The presenter who owns that area answers in under 30 seconds, using the
   answer formula, without looking.
3. Others score it: ✅ correct and complete, 🟡 correct but missed the reason or
   the limit, ❌ wrong.
4. Any 🟡 or ❌: read the model answer aloud, move on, and ask it again at the
   end.
5. Then swap: each presenter answers two questions from someone else's area.
   This is what saves you when a teammate is stuck.

---

## 2. The project in 60 seconds

Memorize this. Every presenter should be able to give it.

> After a flood, responders need to know **where the water is**, fast, over
> areas too big to look at by hand. We built a system that reads **Sentinel-1
> radar** satellite images, which see through clouds, and gives every 10-metre
> pixel a **probability of water**. It then adds up the water in each image
> tile, **leaves out rivers and lakes that are always there**, and produces a
> **ranked list of the most flooded tiles**, flagging the ones the model is
> least sure about so a person checks them first.
>
> We used the **Sen1Floods11** dataset: about 14 GB of images from **11 floods on
> 6 continents**, which comes to about **1.27 billion labelled pixels**. **Apache
> Spark** turns the images into one big table of pixels and trains and scores
> the tabular models across machines. A **U-Net**, a neural network for images,
> trained on one GPU, is our strongest model. We hold back one entire flood, in
> **Bolivia**, to test on a flood the models have never seen.

Three numbers to remember (validation set, 89 tiles):

- **0.507** IoU: plain radar threshold (Otsu), the bar to beat.
- **0.655** IoU: our best radar-only model (U-Net).
- **0.854** IoU: U-Net with optical imagery added. Big gain, with caveats (section 7).

---

## 3. Background you need

### Satellites

| | Sentinel-1 | Sentinel-2 |
|---|---|---|
| Kind | **Radar** (SAR, synthetic aperture radar). The satellite sends microwaves and measures what bounces back. | **Optical** camera, 13 colour bands from visible to infrared |
| Clouds | Sees through clouds, day or night | Blocked by clouds |
| What water looks like | **Dark.** Calm water is like a mirror: the signal bounces away and little comes back. | Water absorbs near-infrared and shortwave infrared, so it is dark in those bands and stands out in water indices |
| Bands we use | **VV** and **VH**: two polarizations (how the wave is sent and received), in decibels (dB) | All 13; we derive **NDWI** and **MNDWI** from green, NIR and SWIR |
| Weak spots | Wind-roughened water looks brighter; flooded forest and flooded streets can look *bright* (the signal bounces off water then a wall or trunk) | Clouds, which are common during floods |

**Why radar is the core of the project:** floods come with storms, storms come
with clouds, and radar is the only one of the two that works then.

### The dataset: Sen1Floods11

- **Chips** (tiles) of **512 × 512 pixels at 10 m**, so each covers about 5 km × 5 km.
- **446 hand-labelled chips**: radar, optical and a human-drawn label for every
  pixel (water / not water / no data). About **117 million pixels**.
- **4,384 weakly labelled chips**: radar, with labels made automatically
  (an Otsu threshold on radar, or a water index on optical). About **1.15
  billion pixels**. Cheap but noisy.
- **JRC permanent water**: a map of where water normally is (rivers, lakes).
- **Splits** for the hand-labelled chips, set by the dataset authors:

| Split | Chips | Used for |
|---|---|---|
| train | 252 | fitting models |
| valid | 89 | comparing models, choosing thresholds |
| test | 90 | the final score, once |
| Bolivia | 15 | the final score on a flood no model has seen, once |

The 11 flood events: Bolivia, Ghana, India, Mekong, Nigeria, Pakistan,
Paraguay, Somalia, Spain, Sri Lanka, USA.

### Measuring success

- **IoU (intersection over union)** for the water class: the overlap of
  predicted water and true water, divided by everything that is water in
  either. 1.0 is perfect, 0 is no overlap. It ignores the easy dry pixels, so
  it is much harder to inflate than accuracy.
  `IoU = TP / (TP + FP + FN)`
- **Precision**: of the pixels we called water, the share that are water.
  Low precision = false alarms (sending boats to dry land).
- **Recall**: of the water pixels, the share we found. Low recall = missed
  flooding (nobody goes where help is needed).
- **Why not accuracy?** About 90% of pixels are dry. A model that says "dry"
  everywhere is 90% accurate and useless. Its IoU is 0.

### The models, in one line each

- **Otsu threshold**: pick the radar brightness that best splits a bimodal
  histogram into dark (water) and bright (land). No training. Our floor.
- **XGBoost**: hundreds of small decision trees, each correcting the last.
  Looks at one pixel at a time, as a row of numbers. Strong on tables.
- **U-Net**: a convolutional neural network that takes the whole image and
  outputs a map. Shrinks the image to understand the context, then grows it
  back, copying fine detail across ("skip connections") so edges stay sharp.
- **Logistic regression / random forest** (planned): simpler Spark MLlib models
  for comparison.

### Spark terms

- **Spark**: runs one computation across many machines by splitting the data
  into partitions.
- **Parquet**: a column-based, compressed file format. Spark reads only the
  columns and partitions it needs.
- **Partitioned by event**: one folder per flood event, so "everything except
  Ghana" reads whole folders and skips the rest.
- **mapInPandas**: lets Spark run ordinary Python (here: reading a GeoTIFF with
  rasterio) on each chunk of data in parallel.
- **sampleBy**: draw a different fraction of rows from each class, e.g. keep
  46% of water rows and 5% of dry rows.
- **Shuffle**: moving data between machines. Expensive; we designed the
  features so none is needed.

---

## 4. Architecture

### The whole system

```mermaid
flowchart TD
  subgraph Data["Sen1Floods11 (about 14 GB of GeoTIFF chips)"]
    S1[Sentinel-1 radar<br/>VV, VH]
    S2[Sentinel-2 optical<br/>13 bands]
    LB[Labels<br/>hand or weak]
    JRC[JRC permanent water]
  end

  subgraph Prep["Preprocessing (Spark, one chip per task)"]
    V[Valid-pixel rule<br/>drop no-data and missing radar]
    N[Clip 0.1-99.9 percentile<br/>stats from train only]
    F[Features per pixel<br/>VV, VH, VV-VH, 3x3 and 7x7 mean/std,<br/>NDWI, MNDWI]
  end

  PT[(Pixel table, Parquet<br/>one row per pixel<br/>partitioned by event)]

  subgraph Models
    OT[Otsu threshold<br/>reference]
    XS[XGBoost on Spark<br/>and on one machine]
    UN[U-Net on one GPU<br/>reads whole chips]
  end

  SC[One scorer for all models<br/>IoU, precision, recall<br/>per event, per chip]
  TR[Triage list<br/>flooded area minus permanent water<br/>ranked, uncertain chips flagged]
  DB[Dashboard<br/>map, one overlay at a time<br/>triage table planned]

  S1 & S2 & LB & JRC --> V --> N --> F --> PT
  PT --> XS
  S1 & S2 & LB --> UN
  S1 --> OT
  OT & XS & UN --> SC --> TR --> DB
```

**Two paths to the same scorer.** The tabular path (Spark → pixel table →
XGBoost) is the big-data path: it handles the billion-row table across
machines. The image path (chips → U-Net on a GPU) is the accuracy path: it
sees whole images. Both produce a water probability for every pixel, and one
shared scorer judges them on exactly the same pixels, so the comparison is fair.

### Walk through one chip

Use this as the narrative on the architecture slide.

1. **Read.** Spark gives one chip to one task. The task opens its radar,
   optical, label and permanent-water files.
2. **Keep valid pixels.** Drop pixels with no label (−1) or missing radar.
3. **Clip.** Radar values outside the 0.1–99.9 percentile range of the
   *training* chips are pulled in to that range, so a few extreme reflections
   (metal roofs, ships) do not distort everything.
4. **Features.** For each pixel: VV, VH, their difference, the average and
   spread of VV and VH in a 3×3 and a 7×7 window around it, and, with optical,
   NDWI and MNDWI. The windows stay inside the chip, so no data moves between
   machines.
5. **Write** one row per pixel to the Parquet pixel table, in the folder for its
   flood event.
6. **Predict.** XGBoost reads rows; the U-Net reads the whole chip. Each gives a
   water probability per pixel.
7. **Score.** Compare with the label at 19 thresholds (0.05 to 0.95) at once;
   pick the threshold with the best validation IoU.
8. **Triage.** Count predicted water outside permanent water → flooded share
   of the chip. Average the uncertainty → how sure the model is. Rank.

### Where each part lives (for reference only)

| Part | File |
|---|---|
| Valid-pixel rule, splits, held-out data | `floodmap/data.py` |
| Clipping and standardization | `floodmap/normalize.py`, `artifacts/norm_stats.json` |
| Pixel-table columns | `floodmap/columns.py` |
| Features | `floodmap/features.py` |
| XGBoost settings | `floodmap/models/xgboost_model.py` |
| U-Net | `floodmap/models/unet.py` |
| Scoring and triage table | `floodmap/metrics.py` |
| Spark training and scoring | `scripts/train_xgboost_spark.py` |

### How big is it?

| Thing | Size |
|---|---|
| Raw images | about 14 GB (hand-labelled 1.9 GB, weak radar 7.4 GB, weak optical 25.7 GB if fetched) |
| Hand-labelled pixels | 446 × 512 × 512 ≈ 117 million |
| Weak pixels | 4,384 × 512 × 512 ≈ 1.15 billion |
| Pixel table, train split, hand-labelled only | 57.3 million rows, 2.7 GB Parquet |
| Pixel table, valid split | 20.3 million rows, 1.3 GB |
| Full pixel table, all chips | ~1.2 billion rows before dropping no-data · `RESULTS-TBD` final count and size |
| Features per row | 11 radar, 13 with optical |
| U-Net size | 7.8 million parameters |

---

## 5. Decision log: what we chose and why

Each entry: the choice, why, what we gave up, and the question it answers.
This is the most important section for Q&A.

### Data

**D1. Radar (Sentinel-1) is the core input, optical is optional.**
*Why:* floods happen under clouds; radar works through them, optical does not.
*Gave up:* accuracy. Optical adds about 0.2 IoU, but it would not be available
for many real floods. *Answers:* "Why not just use the optical images?"

**D2. Split by whole chips, never by pixel; hold out Bolivia entirely.**
*Why:* neighbouring pixels are almost identical; a pixel split leaks the answer.
Holding out a whole flood tests whether the model works on a new place and
event, which is the real use case. *Gave up:* some training data.
*Answers:* "How do you know it generalizes?"

**D3. Test and Bolivia are scored once, at the end.**
*Why:* every time you look at a test score and change something, the test
becomes part of training. *Answers:* "Did you tune on the test set?" (No.)

**D4. Weakly labelled Bolivia chips are never used for training.**
*Why:* they cover the same flood as the held-out test; using them would leak.

**D5. One rule for "valid pixel", shared by every model.**
A pixel counts only if it has a label and both radar bands. *Why:* otherwise
models could be scored on different pixels and the comparison would be unfair.

**D6. Clip radar to the 0.1–99.9 percentile, with statistics from training chips only.**
*Why clip:* radar has rare, extremely bright returns (buildings, ships) that
would dominate averages. *Why training only:* using validation or test data to
set any number leaks information about them.

**D7. Subtract permanent water (JRC) from predicted water.**
*Why:* a river in its normal bed is water but not flood. Responders need the
*new* water. *Answers:* "Isn't every river counted as flooded?"

### Big data

**D8. Spark turns the chips into one pixel table in Parquet, partitioned by event.**
*Why Spark:* the full table is about 1.2 billion rows, too big to train on in
one Python process, and each chip can be processed independently, which is
exactly what Spark parallelizes well. *Why Parquet:* compressed, column-based,
Spark reads only what it needs, and every step writes a file so it can be
rerun alone. *Why by event:* leave-one-event-out training reads whole folders.

**D9. One chip at a time with `mapInPandas`; features computed inside the chip.**
*Why:* Spark reads the GeoTIFF bytes from HDFS in parallel and groups the
rasters by chip for Rasterio to decode on an executor. This requires moving
the chip's raster bytes to the same task; the 3×3 and 7×7 feature windows
then need no pixel-level shuffle across chips.
*Gave up:* windows at the chip edge are smaller (they shrink rather than pad).

**D10. Balance classes for training with `sampleBy`; never for scoring.**
*Why:* about 90% of pixels are dry, so a model trained on the raw mix learns to
say "dry". Sampling 46% of water rows and 5% of dry rows gives about 5 million
rows, half water. *But* scoring must use the true mix: if you score on a
balanced table, most dry pixels are missing, so false alarms are undercounted
and precision and IoU look better than they are.

**D11. The threshold is chosen on validation, not left at 0.5.**
*Why:* a model trained on 50% water thinks water is more common than it is,
so its probabilities run high. XGBoost at 0.5 scores 0.487; at its validation
threshold (0.80) it scores 0.606. *Answers:* "Why 0.8 and not 0.5?"

**D12. Spark XGBoost and single-machine XGBoost share settings but not code.**
*Why:* they agree within 0.001 IoU, which checks both the distributed training
and the distributed scoring. *Answers:* "How do you know the Spark version is
correct?"

**D13. Scoring in Spark is one aggregation to per-chip counts.**
For each chip and each of 19 thresholds, count true positives, false
positives and predicted flood pixels. *Why:* only about 90 small rows (one per
chip) come back to the driver, not 20 million pixel predictions.

### Models

**D14. Treat it as image segmentation; U-Net is the main model.**
*Why:* water is a shape. A pixel's neighbours matter (a dark pixel in a dark
area is likely water; a lone dark pixel may be radar noise or shadow). U-Net
learns that context itself. *Evidence:* U-Net beats XGBoost on radar (0.655 vs
0.606) and with optical (0.854 vs 0.829).

**D15. Still build XGBoost.**
*Why:* it is the model that runs on the Spark pixel table, it is the strongest
standard choice for tabular data, it trains in under a minute, and it shows
how much handcrafted context (the window features) can replace a CNN.

**D16. Give XGBoost window statistics as features.**
*Why:* a tree sees one row at a time and has no idea what is next to it. The
3×3 and 7×7 mean and spread give it a summary of the neighbourhood. The spread
also catches radar speckle (grainy noise).

**D17. U-Net loss = cross-entropy + Dice, ignoring invalid pixels.**
*Why:* cross-entropy scores each pixel; Dice scores the overlap with true water,
like IoU, so the 90% dry pixels do not drown out the water. Invalid pixels are
masked out so they cannot teach the model anything.

**D18. U-Net trains on random 256 × 256 crops, with flips and quarter turns.**
*Why:* more varied training examples from 252 chips, less GPU memory, and
satellite images have no "up", so rotations are valid. The network is fully
convolutional, so it runs on full 512 × 512 chips at test time.

**D19. Screen many candidates cheaply, then train the best two fully.**
*Why:* choosing the model before testing is guessing. The proposal lists Otsu,
NDWI threshold, logistic regression, random forest, XGBoost, U-Net and
DeepLabV3+.

**D20. Weak labels: the main experiment.**
Do 4,384 noisy automatic chips help, compared with 252 hand-labelled ones?
We tested Otsu and S2-index weak-label replacement, and adding S2-index weak
crops to hand data. Weak-only training followed by fine-tuning remains unrun.
See the weak-label results in section 6.

### Evaluation and triage

**D21. Main metric is water IoU, pooled over all pixels.**
*Why IoU:* ignores the easy dry pixels. *Why pooled:* a chip with 5 water
pixels would otherwise count as much as a chip with 50,000. *Gave up:* our
number cannot be compared directly with the paper, which reports a mean of
per-chip IoUs.

**D22. Also report precision and recall, per event, and Bolivia alone.**
*Why:* both errors matter (missing flood vs false alarm), and an average over
events can hide one event where the model fails.

**D23. Uncertainty = average binary entropy of the chip's probabilities.**
Entropy is 0 when the model says 0% or 100%, and 1 at 50/50. A chip with high
average entropy is one the model is unsure about. *Why:* cheap, needs no extra
model, works for any model that outputs probabilities.

**D24. Triage ranks by predicted flooded share; uncertain chips are flagged.**
*Why:* an analyst's time is the bottleneck. Most-flooded first; least-certain
gets a human check.

---

## 6. Results

### Validation (final for screening; these numbers will not change)

89 chips, 20.3 million scored pixels, 11.0% water. One run each.

| Model | Inputs | IoU | Precision | Recall | Threshold |
|---|---|---|---|---|---|
| U-Net | radar + optical | **0.854** | 0.929 | 0.914 | 0.40 |
| XGBoost | radar + NDWI, MNDWI | 0.829 | 0.898 | 0.916 | 0.85 |
| U-Net | radar | **0.655** | 0.791 | 0.792 | 0.55 |
| XGBoost | radar | 0.606 | 0.790 | 0.722 | 0.80 |
| XGBoost on Spark | radar | 0.606 | 0.788 | 0.724 | 0.80 |
| Otsu threshold | radar | 0.507 | 0.634 | 0.716 | n/a |
| NDWI threshold | optical | `RESULTS-TBD` | | | |
| Logistic regression (Spark) | radar | `RESULTS-TBD` | | | |
| Random forest (Spark) | radar | `RESULTS-TBD` | | | |

**How to read it:**

- Every trained model beats the Otsu threshold. Radar-only U-Net gains about
  0.15 IoU over it.
- U-Net beats XGBoost on the same inputs: image context helps.
- Optical adds about 0.2 IoU, with the caveats in section 7.
- Spark and single-machine XGBoost agree to 0.001: the distributed version is
  correct.
- Differences under about 0.02 are noise (U-Net moves 0.01 between epochs).

### The main question: do weak labels help?

| Model and training setting | Mean validation IoU | Seeds |
|---|---:|---:|
| U-Net, hand only | 0.652 | 6 |
| U-Net, hand + 1,008 S2-index weak crops per epoch | 0.668 | 6 |
| U-Net, hand + 3,024 S2-index weak crops per epoch | 0.669 | 3 |
| Spark XGBoost, hand only | 0.606481 | 3 |
| Spark XGBoost, 25% S2-index weak-row replacement | 0.606776 | 3 |

S2-index weak crops give the U-Net a small gain at 1,008 crops per epoch.
For XGBoost, the selected 25% weak-row setting is effectively tied with
hand-only. Otsu weak labels lower validation IoU as their share increases.
The weak-only-then-fine-tune U-Net setting has not been run (D2). See
[UNET_EXPERIMENTS.md](UNET_EXPERIMENTS.md) and
[XGBOOST_EXPERIMENTS.md](XGBOOST_EXPERIMENTS.md) for the full comparisons.

### Leave-one-event-out (Spark models) `RESULTS-TBD`

Mean IoU across held-out events, and the worst event: `RESULTS-TBD`

### Final models, scored once

The selected models were chosen on validation and scored once on test and
Bolivia. Both use Sentinel-1 inputs; the U-Net uses hand labels plus 1,008
S2-index weak crops per epoch, and Spark XGBoost uses 25% S2-index weak-row
replacement.

| Model | Test IoU (precision / recall) | Bolivia IoU (precision / recall) | Area MAE, test / Bolivia (pp) |
|---|---|---|---|
| U-Net | 0.682 (0.812 / 0.810) | 0.675 (0.848 / 0.767) | 2.94 / — |
| Spark XGBoost | 0.638 (0.811 / 0.749) | 0.593 (0.888 / 0.641) | 3.68 / 4.80 |
| Otsu reference | 0.555 (0.682 / 0.748) | Not scored | 6.19 / — |

See [RESULTS.md](RESULTS.md) for the common-pixel comparison, per-event
results, provenance, and Otsu reproduction steps.

### Cluster run `RESULTS-TBD`

| Executors × cores | Memory | Input size | Output rows / size | Wall time | Local-mode time |
|---|---|---|---|---|---|
| `RESULTS-TBD` | | | | | |

### Triage

The list ranks chips by predicted flooded share and flags the 15% with the
highest mean prediction entropy. On test, its flooded-share rank correlation
is 0.821 and it finds 9 of the 10 most flooded chips in its top 10. The
flagged-chip area error is 11.2 pp versus 1.5 pp for the rest. On Bolivia,
rank correlation is 0.918 and flagged-chip error is 6.2 pp versus 2.5 pp for
the rest. See [RESULTS.md](RESULTS.md#triage-list) for validation results and
the complete details.

---

## 7. Limitations, said before anyone asks

Raising these yourself shows you understand the work. Each has a short answer.

1. **The optical gain is probably overstated.** The hand labels were drawn
   while looking at the optical image, so a model that sees the optical image
   has an advantage on these labels. The reported optical scores predate
   applying our cloud heuristic. In a real flood the optical image is often
   blocked by clouds. That is why radar
   only is the honest headline.
2. **The U-Net numbers are slightly optimistic.** The best epoch was picked on
   the same validation chips we report. The mean of the last 10 epochs is
   0.629 (radar) and 0.847 (with optical). The test and Bolivia numbers do not
   have this problem.
3. **Replication differs by experiment.** Selected U-Net hand-only and
   hand-plus-1,008 settings have six seeds; XGBoost weak-share runs have three,
   while the initial XGBoost parameter grid used one seed per setting. Small
   differences should be interpreted in light of those replication levels.
4. **Our IoU is not the paper's IoU.** We pool pixels; the Sen1Floods11 paper
   averages per-chip IoU. Do not put them side by side as if equal.
5. **Radar's known blind spots.** Flooded forest and flooded city streets can
   look bright instead of dark; wind makes water rougher and brighter;
   mountain shadows look dark like water. A model trained on 11 events has
   seen some of these, not all.
6. **"Big data" is in the pixel table, not the raw files.** 14 GB of images is
   not huge; about 1.2 billion potential pixel rows, mostly weakly labeled
   training data, is. Be ready to say this plainly.
7. **Weak labels are noisy and their source matters.** Otsu-derived weak labels
   lower validation IoU; S2-index weak labels give the U-Net a small gain and
   leave XGBoost nearly unchanged.
8. Items still open (see [ROADMAP.md](ROADMAP.md)):
   - Complete the A5 ingest record with weak Otsu counts/shares and per-split timings.
   - Run the NDWI, logistic regression, and random forest baselines (C2–C4).
   - Run leave-one-event-out evaluation (E1) and record cluster wall-time comparisons (H1).
   - Add the Bolivia descriptive EDA summary (B1).
   - Add the geographic overview and triage table to the dashboard (G1); the current one-overlay-at-a-time design is intentional.

---

## 8. Q&A bank

Model answers, short enough to say aloud. Owner in brackets: **D** data and
Spark, **M** models, **E** evaluation and triage, **P** problem and overall.

### The problem

**Q1. Who would use this, and for what? [P]**
Emergency managers and agencies, right after a flood. It gives a water map per
tile and a ranked list of the most flooded tiles, with uncertain ones flagged,
so analysts look at the worst and least certain areas first.

**Q2. Why satellites, and why radar? [P]**
Satellites cover thousands of square kilometres in one pass. Radar sees through
clouds and at night; floods come with storms and clouds, so optical cameras
are often blind exactly when needed.

**Q3. Why not just threshold the radar image? It's dark water, after all. [M]**
That is our baseline, Otsu: 0.507 IoU. A single cut-off fails on wind-roughened
water, radar shadows and speckle noise. A model that uses texture and context
does better: 0.655 for the radar-only U-Net.

**Q4. What makes this a big data problem? [D]**
The pixel table: about 1.2 billion labelled pixels across hand and weak chips,
each with 11–13 features. That does not fit in one Python process. The raw
images are only 14 GB; the size comes from turning every pixel into a row.

### Data

**Q5. What's in the dataset? [D]**
Sen1Floods11: 512×512 chips at 10 m from 11 floods on 6 continents. 446 chips
labelled by hand, 4,384 labelled automatically. Each has radar, and the hand
chips also have optical and a permanent-water mask.

**Q6. What does a label of −1 mean, and what do you do with it? [D]**
No data (for example cloud or image edge in the labelling). Those pixels are
dropped from training and scoring, along with pixels missing radar. One shared
rule decides this for every model.

**Q7. How did you split the data? [D]**
The dataset's own split: 252 train, 89 validation, 90 test chips, plus the
15-chip Bolivia flood held out entirely. Split by whole chip, never by pixel,
because neighbouring pixels are near-copies.

**Q8. Why hold out Bolivia specifically? [E]**
The dataset authors set it aside as the unseen-event test. Real use means
running on a flood the model has never seen, so that is the number that
matters most.

**Q9. How do you normalize, and why only with training data? [D]**
Clip each band to its 0.1–99.9 percentile range, then standardize to mean 0,
spread 1. All numbers come from training chips; using validation or test data
for any setting leaks information about them.

**Q10. What features do the tabular models get? [D]**
VV, VH, VV−VH, plus the mean and standard deviation of VV and VH in 3×3 and 7×7
windows (8 features), and NDWI and MNDWI with optical. 11 or 13 in total.

**Q11. Why VV minus VH? [D]**
The two polarizations respond differently to surface type (open water,
vegetation, buildings), so their difference carries information neither has
alone. In dB a difference is a ratio, a standard radar feature. The tree model
could learn it, but handing it over directly makes it cheaper to use.

**Q12. What are NDWI and MNDWI? [D]**
Water indices from optical bands. NDWI = (green − NIR)/(green + NIR); MNDWI uses
shortwave infrared instead of NIR, which separates water from built-up areas
better. Water gives high values.

**Q13. What's permanent water and why subtract it? [E]**
A map from the EU's JRC of where water normally is. We subtract it because a
river in its usual bed is not flooding. Triage needs new water only.

**Q14. Clouds in the optical images? [D]**
The dataset does not provide a cloud mask, so we implemented a brightness and
cirrus-band heuristic that marks cloudy pixels and treats their optical
features as missing. The optical model scores have not been rerun with this
flag; see the caveat in section 6 and the B3 analysis in `EDA.md`.

### Spark

**Q15. What exactly does Spark do here? [D]**
Three things: turns the GeoTIFF chips into the Parquet pixel table, one chip
per task; trains the tabular models on that table (XGBoost, and the planned
logistic regression and random forest); and scores them with one aggregation.

**Q16. Why Parquet? [D]**
Column-based and compressed; Spark reads only the columns and partitions it
needs; and each step writes a file, so any step can be rerun alone.

**Q17. Why partition by flood event? [D]**
Leave-one-event-out training reads "all events but one" as whole folders, and
per-event analysis never scans the other events.

**Q18. What is mapInPandas and why use it? [D]**
It runs ordinary Python on each partition in parallel. Spark cannot read
GeoTIFFs itself, so Spark reads their HDFS bytes, groups the rasters by chip,
and an executor decodes one chip at a time with rasterio, computes features
in numpy, and returns a table.

**Q19. Did you avoid shuffles? How? [D]**
The ingest moves each chip's raster bytes to one executor so its bands and
labels can be decoded together. After that, window features need no
cross-chip/pixel shuffle. Scoring groups by chip, a small aggregation.

**Q20. How do you handle class imbalance? [D]**
Water is about 10% of pixels. For training, `sampleBy` keeps about 46% of water
rows and 5% of dry rows: 5 million rows, half water. Validation and test keep
their true mix.

**Q21. Why not score on the balanced table too? [E]**
Most dry pixels would be missing, so false alarms would be undercounted and
precision and IoU would look better than they are.

**Q22. How do you know the Spark version is correct? [D]**
It shares settings, not code, with the single-machine version. Both score
0.606 IoU, agreeing within 0.001, so both training and scoring check out.

**Q23. Did it run on a cluster? How many machines, how fast? [D]**
Yes. A YARN run succeeded through a CSU lab cluster node manager. The executor
configuration and wall time are specific to each account and run; use that
run's job logs rather than assuming a shared cluster size or timing.

**Q24. Why not train the U-Net with Spark? [M]**
A U-Net needs a GPU and whole images; 252 chips train in about 2 minutes on one
GPU. Distributing that would add overhead and no benefit. Spark is used where
the data is big: the billion-row pixel table.

### Models

**Q25. Why U-Net? [M]**
Water is a shape, so neighbours matter. U-Net shrinks the image to see wide
context, then rebuilds full resolution, copying detail across so edges stay
sharp. It is the standard choice for segmentation and our best model.

**Q26. How big is the U-Net, and how is it trained? [M]**
7.8 million parameters, 4 levels down and up, 32 to 512 channels. 40 epochs on
random 256×256 crops with flips and rotations, AdamW with a one-cycle learning
rate, best epoch kept by validation IoU. About 2 minutes on one 16 GB GPU for
radar only.

**Q27. What loss do you use? [M]**
Cross-entropy plus Dice, ignoring invalid pixels. Dice measures overlap with
true water, like IoU, so the dry 90% do not dominate.

**Q28. Why also XGBoost if U-Net wins? [M]**
It is the model that runs on Spark over the pixel table, it is the standard
strong model for tables, it trains in under a minute, and it is close with
optical (0.829 vs 0.854).

**Q29. XGBoost settings? [M]**
The selected depth-8 configuration uses learning rate 0.05 and 400 trees, with
80% row and feature subsampling, histogram splits, and minimum child weight 10.
The initial hand-only reference used learning rate 0.1.

**Q30. Why is the XGBoost threshold 0.8, not 0.5? [M]**
It trained on 50% water against about 10% in reality, so its probabilities run
high. The threshold is chosen on validation: 0.487 IoU at 0.5, 0.606 at 0.80.

**Q31. Why not a pretrained model? [M]**
Standard pretrained networks are trained on colour photos with 3 channels; our
input is 2 radar channels in dB, which look nothing like photos. Training from
scratch is fast here (minutes). DeepLabV3+ was listed as a comparison.
`RESULTS-TBD` if DeepLabV3+ was run.

**Q32. Do weak labels help? [M]**
S2-index weak crops raise the U-Net's mean validation IoU from 0.652 to
0.668 with 1,008 crops per epoch. XGBoost's selected 25% S2-index replacement
is effectively tied with hand-only (0.606776 vs 0.606481). Otsu weak labels
lower both models' scores as their share rises. Weak-only U-Net pretraining
followed by fine-tuning remains unrun.

**Q33. How did you pick the final model? [E]**
Screen all candidates on validation, take the best two, tune them on
validation, pick by validation IoU, then score test and Bolivia once.
The selected U-Net uses hand labels plus 1,008 S2-index weak crops per epoch;
the selected Spark XGBoost uses 25% S2-index weak-row replacement. Their test
IoUs are 0.682 and 0.638, respectively. Full results are in `RESULTS.md`.

### Evaluation

**Q34. Why IoU and not accuracy? [E]**
About 90% of pixels are dry, so "all dry" is 90% accurate and useless. IoU
counts only water: overlap over union of predicted and true water.

**Q35. Pooled IoU vs mean IoU? Can we compare with the paper? [E]**
We add up hits and misses over all pixels, then divide once. The paper averages
per-chip IoU. Different numbers; we do not compare them directly.

**Q36. Which matters more, precision or recall? [E]**
Both, which is why we report both. Low recall misses flooded areas; low
precision sends crews to dry land. The threshold balances them through IoU.

**Q37. How do you measure uncertainty? [E]**
Binary entropy of each pixel's probability: 0 when sure, 1 at 50/50. Averaged
per chip. High average = model unsure = flag for review.

**Q38. How good is the triage list? [E]**
On test, predicted-versus-true flooded-share rank correlation is 0.821, and
9 of the 10 most flooded chips are in the list's top 10. The 15% flagged for
review have 11.2 pp area error, versus 1.5 pp for the others. Bolivia's
flagged chips have 6.2 pp error versus 2.5 pp for the rest. The full breakdown
is in `RESULTS.md`.

**Q39. Is your validation score honest? [E]**
Both models use validation to select settings and thresholds, so validation
scores can be optimistic. U-Net also selects its best epoch on validation;
its last-10-epoch mean is 0.629 for radar and 0.847 with optical. Test and
Bolivia were held out and scored once.

**Q40. What would you do with more time? [P]**
More seeds per run; apply and evaluate the cloud heuristic in the optical
models; add more flood events; tackle flooded forest and urban areas, which
radar finds hard; and run on new floods as the images arrive.

### Curveballs

**Q41. Does the optical result mean we should use optical? [M]**
Not as the final model input. The labels were drawn looking at the optical
image, and the published optical scores predate application of our cloud
heuristic. Clouds also hide the ground during floods, so radar-only remains
the headline.

**Q42. Flooded forest or cities? [M]**
Known weakness of radar: water under trees or between buildings bounces the
signal back brightly instead of away, so it looks like land. Our per-event
breakdown shows where this costs us: Pakistan is the lowest-IoU test event
for both U-Net (0.281) and XGBoost (0.158).

**Q43. Could this run in real time on a new flood? [P]**
The model part is fast: a U-Net scores a whole chip in one pass on a GPU. The
bottleneck is getting a new radar image, since Sentinel-1 passes over a given
place only every several days. We have not built or timed a live pipeline.

**Q44. What did the EDA change? [D]**
The roughly 9.5% water share motivated class-balanced training samples, and
the backscatter distributions informed training-only 0.1–99.9 percentile
clipping. VH separates water from land better than VV. The B3 cloud flag is
implemented, but optical scores have not been rerun with it.

**Q45. What's "Von"? [P]**
`RESULTS-TBD`: the team defines it in one sentence or removes it from the
slides (ROADMAP step F3).

---

## 9. Who presents what

Suggested split, following who owned each area in the proposal. Change it if
the team prefers; every presenter should still be able to give section 2.

| Part | Owner | Slides | Q&A areas |
|---|---|---|---|
| Problem, users, dataset | Carter | why floods, why radar, Sen1Floods11, splits | P, data questions Q5–Q8 |
| Spark pipeline and big data | Vance | architecture diagram, pixel table, sampling, cluster numbers | D (Q9–Q24) |
| Models | Carson | candidates, U-Net, XGBoost, weak-label experiment | M (Q25–Q33, Q41–Q42) |
| Evaluation, triage, demo | Leo | metrics, results tables, Bolivia, triage, dashboard | E (Q34–Q39), demo |

**Backup rule:** each person learns one neighbour's area well enough to answer
the five most likely questions in it (Carter ↔ Vance, Carson ↔ Leo).

### Suggested slide order (about 12 minutes)

1. Title, team (Carter)
2. The problem and who it helps (Carter)
3. Why radar; what water looks like (Carter)
4. Dataset and splits; Bolivia held out (Carter)
5. Architecture diagram (Vance)
6. Spark: chips → pixel table, no shuffle, Parquet by event (Vance)
7. Imbalance and scoring at the true mix; cluster numbers (Vance)
8. Candidate models and why (Carson)
9. Results table: Otsu → XGBoost → U-Net (Carson)
10. Main question: weak labels (Carson)
11. Final test and Bolivia; per-event (Leo)
12. Triage list and dashboard demo (Leo)
13. Limitations and next steps (Leo)
14. Questions

---

## 10. Self-check quiz

Answer aloud, then open the answer.

<details><summary>1. Why is accuracy a bad metric here?</summary>
About 90% of pixels are dry, so predicting "dry" everywhere is 90% accurate with zero water found. IoU ignores true negatives.
</details>

<details><summary>2. What does the Otsu baseline score on validation, and why does it matter?</summary>
0.507 IoU. It needs no training, so any trained model must beat it to be worth anything.
</details>

<details><summary>3. Why is no shuffle needed when building features?</summary>
Each chip is one Spark task, and the 3×3 and 7×7 windows only use pixels inside that chip.
</details>

<details><summary>4. Why are training rows balanced but validation rows not?</summary>
Balancing helps the model learn water; scoring on a balanced table drops most dry pixels and undercounts false alarms, inflating precision and IoU.
</details>

<details><summary>5. Why does XGBoost use a 0.80 threshold?</summary>
It trained on 50% water against about 10% in reality, so its probabilities run high. 0.80 was the best on validation (0.606 vs 0.487 at 0.5).
</details>

<details><summary>6. Two reasons the optical gain may be overstated.</summary>
Hand labels were drawn while looking at the optical image; the reported
optical scores predate applying the project's cloud heuristic. (Third: in
real floods the optical image is often clouded.)
</details>

<details><summary>7. What is subtracted before computing a chip's flooded area, and why?</summary>
JRC permanent water, so rivers and lakes in their normal extent are not counted as flood.
</details>

<details><summary>8. What check shows the Spark XGBoost is correct?</summary>
It matches the single-machine version within 0.001 IoU while sharing only settings, not code.
</details>

<details><summary>9. Why hold out Bolivia as a whole event?</summary>
It tests a flood in a place and time the model has never seen, which is the real use case.
</details>

<details><summary>10. How is a chip flagged as uncertain?</summary>
By its average binary entropy: near 0 when the model is sure, near 1 at 50/50. The most uncertain chips are flagged for review.
</details>

<details><summary>11. Why can't our IoU be compared directly with the paper?</summary>
We pool all pixels before dividing; the paper averages per-chip IoU.
</details>

<details><summary>12. What is the project's main question?</summary>
Whether adding 4,384 weakly labelled chips to the 252 hand-labelled training chips improves the model.
</details>

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Backscatter** | Radar energy returned to the satellite. Low over calm water. |
| **Chip** | One 512 × 512 image tile, about 5 km across. |
| **dB (decibels)** | Log scale for radar values. More negative = darker. |
| **Dice loss** | 1 − overlap score between predicted and true water; trains for overlap. |
| **Entropy (binary)** | Uncertainty of a probability: 0 when 0% or 100%, 1 at 50%. |
| **Epoch** | One pass over the training data. |
| **Event** | One flood (e.g. Ghana). 11 in the dataset. |
| **GeoTIFF** | Image file with map coordinates attached. |
| **Hand label** | Water mask drawn by a person. Accurate, expensive. |
| **IoU** | Intersection over union: overlap / combined area of predicted and true water. |
| **JRC permanent water** | Map of normally-present water from the EU Joint Research Centre. |
| **Leave-one-event-out** | Train on all floods but one, test on that one, repeat for each. |
| **MNDWI** | (green − SWIR)/(green + SWIR); water index from optical bands. |
| **NDWI** | (green − NIR)/(green + NIR); water index from optical bands. |
| **Otsu threshold** | Automatic cut-off that best splits a two-peaked histogram. |
| **Parquet** | Compressed column-based file format used by Spark. |
| **Pixel table** | One row per valid pixel: chip, event, position, features, label. |
| **Precision** | Share of predicted water that is water. |
| **Recall** | Share of water that was found. |
| **SAR** | Synthetic aperture radar; how Sentinel-1 images the ground. |
| **sampleBy** | Spark: sample a different fraction of rows per class. |
| **Segmentation** | Labelling every pixel of an image. |
| **Shuffle** | Spark moving data between machines; slow. |
| **Skip connection** | U-Net copies fine detail from the shrinking half to the growing half. |
| **Speckle** | Grainy noise in radar images. |
| **Threshold** | Probability above which a pixel is called water. |
| **VV / VH** | Radar polarizations: sent and received vertically, or sent vertically and received horizontally. |
| **Weak label** | Water mask made automatically; cheap, noisy. |
| **XGBoost** | Gradient-boosted decision trees: many small trees, each fixing the last one's errors. |

---

## 12. Keeping this handbook current

When results come in:

1. Search this file for `RESULTS-TBD` and fill each one. Delete the marker.
2. Update the three headline numbers in section 2 if the final model changes.
3. Remove finished items from the list in section 7, point 8.
4. Add any new decision to section 5 with its reason, and a Q&A entry for it.
5. Update the status in [ROADMAP.md](ROADMAP.md).
6. Re-run the drill (section 1) on the new numbers.
