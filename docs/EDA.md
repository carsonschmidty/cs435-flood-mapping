# Exploratory data analysis: B1 and B2

Roadmap steps **B1** (water share and no-data rate per event) and **B2** (VV and
VH backscatter for water and not water), computed on the hand-labeled
Sen1Floods11 v1.1 chips.

```bash
python scripts/eda_counts.py --a8-reference <A8 local_pixel_stats.json>   # about 10 s, needs the data
pip install -e ".[eda]" && python scripts/plot_eda.py                     # figures from the CSVs, no data needed
```

The A8 reference is `artifacts/a8/local_pixel_stats.json` on
`carter/a8-local-reference` (`git show origin/carter/a8-local-reference:artifacts/a8/local_pixel_stats.json > a8.json`).

## Data, splits and provenance

| | |
|---|---|
| Inputs | `HandLabeled/S1Hand` and `HandLabeled/LabelHand` GeoTIFFs, read with `floodmap.data.ChipReader` |
| Splits | the dataset's own `train` (252 chips) and `valid` (89 chips) files, unchanged |
| Excluded | `test` and the held-out `bolivia` event: they must not shape modelling decisions, and the script refuses them (see "Why 10 events, not 11") |
| Sampling | **none**: every pixel of every chip is counted |
| Valid pixel | `floodmap.data.valid_mask`: label is not -1 and both radar bands are finite |
| Memory | one chip at a time; B2 keeps fixed 0.1 dB histograms from -60 to 20 dB (out-of-range pixels are counted separately in `b2_summary.csv`) |
| Record | `artifacts/eda/provenance.json`: commit, split-file hashes, options, software, A8 cross-check |

**Cross-check with A8.** The valid-pixel and water counts of all 341 train and
valid chips match the A8 local reference exactly (0 mismatches). Train has
57,279,257 valid pixels, the 57.3M rows expected of the unsampled pixel table.

## Why 10 events, not 11

The roadmap's B1 "done when" says 11 events. Sen1Floods11's hand-labeled set
has 11 flood events, but the 11th, **Bolivia**, is the project's unseen-event
test (`floodmap.data.HELD_OUT_EVENT`). All 15 Bolivia chips are in the
dataset's own `flood_bolivia_data.csv`; none are in the train or valid split
files. The EDA reads only train and valid, so it covers the other 10 events:
Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka
and USA. That is deliberate. B1 and B2 feed modelling decisions (sampling
rates, thresholds), and looking at Bolivia's water share, no-data rate or
backscatter would leak the held-out event into them. The test split is left
out for the same reason. Bolivia's B1 numbers can be added to the final report
after E4, when the held-out data is scored once.

## B1: water share and no-data rate

Water share = water pixels / valid pixels (the pixels models see). No-data
rate = invalid pixels / **all** raster pixels (512 x 512 per chip), so an
event with many unlabeled pixels is not hidden by a smaller denominator.
Invalid = unlabeled (label -1) + labeled but missing a radar band.

| Split | Chips | Pixels | Valid | Water | Water share | Unlabeled | Labeled, no radar | No-data rate |
|---|---|---|---|---|---|---|---|---|
| train | 252 | 66,060,288 | 57,279,257 | 5,446,678 | 9.51% | 8,756,881 | 24,150 | 13.29% |
| valid | 89 | 23,330,816 | 20,274,154 | 2,231,206 | 11.01% | 3,036,091 | 20,571 | 13.10% |

Per event (`artifacts/eda/b1_events.csv`; per chip in `b1_chips.csv`):

| Train event | Chips | Valid | Water | Water share | No-data rate | | Valid event water share | No-data rate |
|---|---|---|---|---|---|---|---|---|
| Ghana | 31 | 5,201,967 | 144,891 | 2.79% | 35.99% | | 14.12% | 35.76% |
| India | 40 | 8,788,754 | 727,230 | 8.27% | 16.18% | | 14.83% | 19.91% |
| Mekong | 18 | 4,342,569 | 1,302,411 | 29.99% | 7.97% | | 15.53% | 15.18% |
| Nigeria | 10 | 2,310,972 | 555,306 | 24.03% | 11.84% | | 27.75% | 7.30% |
| Pakistan | 16 | 3,159,303 | 125,307 | 3.97% | 24.68% | | 7.12% | 29.51% |
| Paraguay | 39 | 9,789,982 | 785,700 | 8.03% | 4.24% | | 10.39% | 2.42% |
| Somalia | 15 | 2,987,449 | 220,578 | 7.38% | 24.03% | | 4.02% | 19.13% |
| Spain | 18 | 4,673,524 | 386,487 | 8.27% | 0.96% | | 17.66% | 0.02% |
| Sri-Lanka | 24 | 5,714,176 | 620,149 | 10.85% | 9.18% | | 7.97% | 6.96% |
| USA | 41 | 10,310,561 | 578,619 | 5.61% | 4.07% | | 3.02% | 0.31% |

Four chips have no valid pixel at all; every pixel is unlabeled:
`Ghana_26376` (train), `Ghana_5079`, `Ghana_234935`, `Ghana_277` (valid).

Figures: `figures/eda/b1_water_share_by_event.png`, `figures/eda/b1_nodata_rate_by_event.png`.

## B2: VV and VH by class

Train split, every valid pixel, raw dB from `S1Hand` (before the 0.1–99.9
percentile clip that `floodmap.features` applies). Mean and std are exact
(float64 sums); percentiles are read off the 0.1 dB histogram, so they are
exact to 0.1 dB. Valid-split rows are in `b2_summary.csv`.

| Band | Class | Pixels | Mean dB | Std dB | p05 | Median | p95 |
|---|---|---|---|---|---|---|---|
| VV | water | 5,446,678 | -16.83 | 5.80 | -25.72 | -17.15 | -7.82 |
| VV | not water | 51,832,579 | -9.78 | 3.16 | -15.12 | -9.62 | -5.10 |
| VH | water | 5,446,678 | -25.74 | 6.88 | -38.00 | -25.49 | -15.46 |
| VH | not water | 51,832,579 | -16.43 | 3.47 | -22.52 | -16.07 | -11.60 |

One cut-off per band, "water where the band is below it", chosen on train and
scored on train and valid (`b2_thresholds.csv`, pixel-pooled IoU like the rest
of the project):

| Band | Rule | Cut | IoU train | IoU valid | Precision valid | Recall valid | Class overlap (train) |
|---|---|---|---|---|---|---|---|
| VV | best IoU on train | -16.8 dB | 0.429 | 0.465 | 0.772 | 0.539 | 0.44 |
| VV | Otsu on pooled train histogram | -12.3 dB | 0.264 | 0.298 | 0.332 | 0.746 | 0.44 |
| VH | best IoU on train | -23.6 dB | 0.465 | 0.493 | 0.708 | 0.619 | 0.34 |
| VH | Otsu on pooled train histogram | -20.5 dB | 0.375 | 0.419 | 0.472 | 0.787 | 0.34 |

Class overlap is the shared area of the two class histograms (0 = fully
separate, 1 = identical).

Figures: `figures/eda/b2_vv_by_class.png`, `figures/eda/b2_vh_by_class.png`,
and both bands side by side in `figures/eda/b2_backscatter_by_class.png`.

## What the numbers say

- **Water is rare and uneven.** 9.5% of valid train pixels are water, from
  2.8% (Ghana) to 30.0% (Mekong). Class weighting or `sampleBy` is needed, and
  per-event scores will swing with the event mix.
- **Train and valid differ per event.** Ghana is 2.8% water in train and 14.1%
  in valid; Mekong 30.0% vs 15.5%; Spain 8.3% vs 17.7%. Per-event validation
  numbers rest on 4–14 chips and should be read as noisy.
- **No-data is almost entirely missing labels**, not missing radar: 8.76M of
  the 8.78M invalid train pixels are unlabeled; only 24,150 labeled pixels
  (0.04% of all pixels) lack a radar band. Ghana (36%), Pakistan (25%) and
  Somalia (24%) lose the most; Spain loses under 1%.
- **VH separates the classes better than VV**: lower overlap (0.34 vs 0.44)
  and a higher best single-cut IoU (0.47 vs 0.43 on train, 0.49 vs 0.47 on
  valid). This is why an Otsu-style threshold works at all.
- **A single global cut is not enough.** The best one reaches only 0.49
  valid IoU, below the dataset's per-chip Otsu labels (0.507) and far below
  XGBoost (0.606) and U-Net (0.655) on radar alone, which use texture and
  spatial context.
- **Otsu's cut sits too high when water is rare.** On the pooled histogram
  Otsu lands at -20.5 dB (VH) and -12.3 dB (VV), several dB above the best
  cut, trading precision for recall.
- **Water in VV is bimodal.** Besides the dark mode near -21 dB, a second
  mode near -11 dB lies inside the not-water range. It is not one event:
  14–73% of each train event's water pixels have VV above -15 dB. These are
  the pixels a backscatter threshold cannot get right.

## What Spark still has to do

The roadmap asks for these aggregations to run in Spark on the A5 pixel
table. Locally they are done and checked against A8. For the formal
completion criteria:

- **B2 can run on the Spark table**: group by band, class and
  `floor(value / 0.1)`, count, and compare with `b2_histograms.csv`. The
  Spark table holds clipped `vv` and `vh` (`floodmap.features`), so it will
  differ from these raw-dB counts in the outer 0.1% tails only. A raw-value
  comparison needs the same clip applied here.
- **B1's water share can run on the Spark table** (rows and `label` per
  event); it equals the A8 numbers already verified here.
- **B1's no-data rate cannot come from the Spark pixel table**: it holds only
  valid pixels. The denominator needs the GeoTIFFs (or chips x 512 x 512 with
  the unlabeled / no-radar split read from the rasters), so in Spark it is a
  `binaryFile` + `mapInPandas` pass over the chips calling
  `floodmap.eda.chip_counts`.
