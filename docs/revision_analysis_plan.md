# Revision analysis plan (fixed before the Step 27 re-analysis)

Version 1.0, 27 November 2026. This file is committed to the repository before any Step 27 analysis is run. Its commit date and hash fix the specifications and decision rules below. Any later deviation will be listed at the end of this file, with its reason and date, and reported in the paper.

## Status of the hypotheses

The termination result is **exploratory**. The association between 850-hPa temperature advection over the northwestern Indo-Gangetic Plain (NW IGP) one day earlier and higher daily termination odds (odds ratio 1.83 per SD) was found by screening 66 lagged predictors. The predictor families were assembled after the data had been inspected. Fixing the models now does not make a re-test on the same data confirmatory.

The re-analysis therefore asks three narrower questions:

1. Is the association stable under fixed specifications, penalized estimation and nested selection?
2. Does it carry information beyond the temperature evolution already observed?
3. Is it consistent with physical evidence that does not depend on the screening, namely back-trajectories and a temperature budget?

The only out-of-sample data are the winters 1981/82–1984/85, which have never been used, plus winter 2025/26 if BMD supplies it. These give a check of direction, not a significance test.

## Data

Existing data are reused unchanged:

- the BMD station series;
- the frozen catalogues;
- the daily 00 UTC ERA5 fields (pressure levels 1000–10 hPa without vertical velocity; single levels, including surface pressure);
- the hourly ERA5 ARCO box series.

New ERA5 data are downloaded only where the archive lacks them (script 27b):

- **6-hourly T, u, v and ω** at 11 levels from 1000 to 300 hPa, 5–50°N, 40–110°E, 25 November to 2 March of each study winter. These serve the budget (item 4) and the trajectories (item 5).
- **00 UTC T, u and v at 850 hPa** for the holdout winters 1981/82–1984/85.
- **Monthly-mean zonal wind at 30 and 50 hPa, 5°S–5°N,** for the QBO.

Where the new 6-hourly data overlap the existing 00 UTC fields, the published 850-hPa advection series is recomputed from the new data as a consistency check.

## Common settings

- **Event catalogue and risk set:** the primary catalogue (85 cold-night spells, 1985/86–2024/25), with risk-set rows for spell days k ≥ 3.
  - The outcome is y = 1 if day k is the last spell day.
  - The two season-end spells are right-censored (260 rows, 83 terminations).
- **Resampling:** winter-block bootstrap with B = 10,000. Two-sided plus-one p-values on the log-odds scale. Benjamini–Hochberg false-discovery-rate control within each stated family.
- **Standardization:** all predictors use the training data only whenever a model is scored out of sample.
- **Information times:**
  - Tmin of day k is observed on the morning of day k.
  - ERA5 box values are 00 UTC (06 LT) fields.
  - Tmax of day k is observed in the evening of day k.

## Item 2: fixed models

Every model adjusts for the same baseline terms: log event age, day of season, the national Tmin anomaly of day k and winter start year.

| Model | Predictors |
|---|---|
| A | Baseline only |
| B | A + NW IGP 850-hPa advection anomaly on day k−1 (terrain-masked, as published) |
| C1 | B + same-day 00 UTC predictors: BD 10-m wind speed anomaly, day-to-day change in T2m−T850 over Bangladesh, day-to-day change in South Asian Z500, BD 850-hPa advection anomaly |
| C2 | C1 + national Tmax anomaly of day k |

- DTR is not added to C2. The Tmin anomaly is already in the model, so DTR would be collinear with Tmax.
- **Reported for every model:**
  - odds ratios with bootstrap 95% intervals;
  - the bootstrap distribution of the log-likelihood gain over the previous model;
  - AIC;
  - events per variable (EPV).
- **Penalized fits:**
  - Firth bias-reduced logistic regression for A, B, C1 and C2;
  - ridge (L2) regression with the penalty chosen by inner leave-one-winter-out cross-validation within each training set;
  - the NW IGP odds ratio across a range of ridge penalties (stability path).
- **Nested selection:**
  - The full 66-candidate lagged screen (likelihood-ratio tests, Benjamini–Hochberg q < 0.05) is repeated inside each leave-one-winter-out training fold.
  - Reported: how often NW IGP advection is selected, and the held-out skill of whatever model is selected.
- **Holdout:** the 1981/82–1984/85 catalogue is built with the frozen thresholds, weights and coverage rules. The NW IGP advection for those winters is computed with the published method (Step 16J code, same terrain mask). Models A and B fitted on 1985/86–2024/25 are then scored on it. If the coverage rules (at least 15 stations and 80% of the area observed) cannot be met in those winters, the holdout is reported as unavailable.

## Item 3: pseudo-forecast

- **Issue time:** 00 UTC (06 LT) on day k. The predictand is termination, that is, whether the Tmin of day k+1 is no longer a national cold night. The lead time is about 24 h.
- **Admissible predictors:** those observed by the issue time. These are the baseline terms, the 00 UTC ERA5 fields of day k and earlier, and NW IGP advection on day k−1 (primary) or day k (secondary).
- **Models compared:** A vs B, with C1 as a third model. C2 is not admissible, because Tmax is observed after the issue time.
- **Validation schemes:**
  1. leave-one-winter-out;
  2. chronological split, training on 1985/86–2004/05 and testing on 2005/06–2024/25, with the reverse split as a check;
  3. expanding-window rolling origin, training on all earlier winters and testing each winter from 1995/96 onward.
- **Scores:**
  - AUC;
  - Brier score;
  - Brier skill score relative to model A and to the training-climatology rate;
  - calibration slope and intercept;
  - reliability diagram.

  Differences between models get winter-block bootstrap 95% intervals.

## Item 4: circularity and temperature budget

- **Persistence model A_T:** A plus the day-to-day change in the national Tmin anomaly (day k minus day k−1) and the day-to-day change in BD T850. B_T is A_T plus NW IGP advection on day k−1.
- **850-hPa budget for the BD and NW IGP boxes**, using the same terrain mask as the published advection:
  - equation: ∂T/∂t = −V·∇T + ω(κT/p − ∂T/∂p) + R;
  - data: 6-hourly ERA5 (T, u, v, ω at 925, 900, 850, 800 and 700 hPa);
  - "day k" for the budget is the 24 h from 00 UTC day k to 00 UTC day k+1, the interval that ends just before the Tmin reading that decides the outcome;
  - the horizontal advection is also decomposed into V′·∇T̄, V̄·∇T′ and V′·∇T′, using the calendar-day climatology;
  - composites aligned on onset and on the last event day (days −5 to +2), with bootstrap intervals.
- **Interpretation:** same-day variables are treated as possible mediators, confounders or shared synoptic signals. No mediation is claimed from the attenuation of an odds ratio.

## Item 5: back-trajectories

- **Model:** 3D kinematic trajectories from 6-hourly ERA5 u, v and ω.
  - Time step 15 min, Petterssen iteration.
  - Interpolation is linear in time and log-pressure and bilinear in space.
  - A trajectory that runs below the ERA5 surface pressure (the daily 00 UTC field, interpolated to the trajectory position) is flagged and stopped.
- **Release:** at 00 UTC on each of the 85 onset days, from a 1° grid of points inside Bangladesh at 850 hPa (primary), 925 hPa and 700 hPa, integrated 120 h backward.
- **Primary metric:** the fraction of trajectories that cross the NW IGP lowland box (25–32°N, 75–88°E, ETOPO1 elevation below 1000 m) within 72 h. Secondary windows are 24, 48 and 120 h. The event-level fraction counts an event when more than half of its release points cross.
- **Null:** three calendar-matched release dates per onset, drawn with a fixed seed from other winters within ±10 calendar days and excluding spell days and the 5 days around them (255 releases). The difference between onset and null gets a winter-block bootstrap 95% interval.
- **Also reported:**
  - trajectory densities;
  - origin sectors, pressure and T along the path;
  - 850-hPa advection composite maps at lags −3, −2, −1 and 0;
  - the same analysis released at 00 UTC on the day after the last event day (termination).
- **Clustering:** k-means on 6-hourly positions, k = 2–6, chosen by silhouette. It is done only if 30–70% of events take the NW IGP route, or if the silhouette is at least 0.5 for some k ≥ 2.

## Item 6: stratosphere

- **Detrending:** winter-mean NAM at 100 hPa and the number of cold-spell days per winter are detrended (linear and LOESS) and correlated (Spearman, bootstrap interval). Their first differences are also correlated. Partial correlations control for DJF ONI and the QBO.
- **SSW test with the winter as the resampling unit:**
  - a logistic model of daily onset on at-risk days;
  - two seasonal harmonics of day of season, plus an indicator for the 0–45 days after a major SSW;
  - overlapping post-SSW windows within one winter merged;
  - a winter-block bootstrap, and a seasonally matched null that moves each SSW to the same calendar date in other winters.
- **Sensitivity:** each of the following is added in turn to the model:
  - DJF ONI;
  - QBO phase (DJF-mean zonal-mean u at 50 hPa, 5°S–5°N, from ERA5);
  - MJO (RMM phase and amplitude; NOAA OMI if RMM is unavailable).

## Items 7–10: secondary findings

- **Item 7, duration:** persistent-minus-short differences in physical units and as Hedges' g with 95% intervals, alongside the minimum detectable effect at 80% power. The wording is "no robust onset differences detected at the available power".
- **Item 8, cold days vs cold nights:**
  - The comparisons are split into three groups:
    - definition-driven (Tmin, Tmax, DTR), descriptive only;
    - partly dependent (ERA5 T2m, skin temperature);
    - independent (cloud, cloud-base fractions, dewpoint and relative humidity, solar and longwave radiation, boundary-layer height, 850-hPa flow and advection, MSLP, Z500).
  - Fog is verified with station visibility and present weather (BMD, or NOAA ISD if coverage allows), using the frequency of fog reports on pure cold-day vs pure cold-night spell days.
- **Item 9, station checks:**
  - the Tmax homogeneity screen, matching the one used for Tmin;
  - a single-breakpoint re-test for Satkhira on Tmin and Tmax;
  - catalogue rebuilds leaving out each of the 26 stations;
  - if the observation-time metadata are not confirmed, a one-day Tmax shift sensitivity test.
- **Item 10, definitions and trends:**
  - one robustness matrix across all catalogues;
  - trends with winter-block bootstrap intervals and Theil–Sen slopes, using the same intervals for the least-squares and rank statistics;
  - cold-spell days missed by the Tmin-percentile index, counted separately from days missed by BMD's 10 °C operational criterion.

## Decision rules

| Item | Kept in the main text if… | Otherwise |
|---|---|---|
| 2 | B improves on A (bootstrap 95% interval of the log-likelihood gain above 0), the Firth odds ratio interval excludes 1, NW IGP advection is selected in at least half of the nested folds, and the holdout sign agrees where available | Supplement only; not a headline |
| 3 | The Brier skill score of B over A has a 95% interval excluding 0 in both the leave-one-winter-out and rolling-origin schemes, with a calibration slope of 0.8–1.2 | "A diagnostic association without demonstrated forecast skill" |
| 4 | The NW IGP odds ratio interval excludes 1 in B_T, and horizontal advection is the largest positive term of the BD 850-hPa budget over the three 24-h windows starting on days −2, −1 and 0 relative to the last event day | Described as a correlate of the warming, not as a driver |
| 5 | The 72-h crossing fraction exceeds the null (difference interval above 0), and more than half of the onsets take mainly the NW IGP route | The pathway is described as the climatological route; the claim is reworded |
| 6 | All of the following: the detrended correlation interval excludes 0; the winter-unit SSW rate-ratio interval excludes 1; both hold after the ONI, QBO and MJO adjustments; at least one pathway diagnostic is consistent | Moved to the Supplement, with two or three sentences in the Discussion |
| 8 | Station reports show significantly more fog on pure cold days than on pure cold nights | "Fog- or low-stratus-like" throughout |
| 9 | Key odds ratios change by less than 25%, and their intervals stay clear of 1, in the leave-one-station-out and without-Satkhira versions | Reported as a limitation; the claim is softened |
| 10 | A trend is interpreted only if its 95% interval excludes 0 | Reported as not significant |

All results are reported whatever their outcome: in the main text or in the Supplement.

## Deviations and clarifications

1. **27 November 2026: clarification, recorded before any Step 27 analysis was run.**
   - *The problem:* the in-sample log-likelihood gain of a nested model can never be negative. The item-2 rule "bootstrap 95% interval of the log-likelihood gain above 0" would therefore be met trivially.
   - *The fix:* the gain is evaluated out of sample. In each winter-block bootstrap replicate, both models are fitted on the in-bag winters, and their mean log-likelihood per risk-set day is compared on the out-of-bag winters.
   - *Also reported:* the in-sample likelihood-ratio test and AIC.
2. **27 November 2026: clarification, recorded before any Step 27 analysis was run.**
   - Inside each training fold of the nested 66-candidate screen, candidates are tested with likelihood-ratio tests, followed by Benjamini–Hochberg q < 0.05.
   - The selection rules are those of the published nested validation: DTR is skipped, and a candidate correlated |r| > 0.8 with an already selected, stronger predictor is skipped.
   - Likelihood-ratio tests replace bootstrap tests here because a bootstrap test for each candidate in each fold would need about 22 million model fits.
3. **27 November 2026: clarification, recorded before the budget and trajectory analyses were run.**
   - The item-4 budget criterion compares the terms as **anomalies** from their 1991–2020 calendar-day climatology (±7 days), because the question is what drives the warming relative to normal. The total (not anomaly) terms are reported as well.
   - The trajectory release points are the integer-degree grid points that fall inside the Bangladesh boundary.
   - In the trajectory comparison, the onset and null fractions are paired by event. Each onset is compared with the mean of its own three null releases, and the bootstrap resamples the winters of the onsets.
4. **27 November 2026: deviation in data handling, recorded before any analysis of the new ERA5 data was run.**
   - *Why:* ECMWF's October 2026 Data Stores announcement asks users to submit requests sequentially rather than in parallel or in large batches, and single requests were waiting hours in the queue.
   - *What changed:* the 27b download was restructured into 16 sequential requests.
     - The 6-hourly fields are retrieved as GRIB in 3-year blocks and split locally into per-winter netCDF files.
     - They cover 8 pressure levels (1000, 925, 850, 775, 700, 600, 500 and 400 hPa) over 10–45°N, 50–105°E, instead of 11 levels over 5–50°N, 40–110°E.
     - The holdout fields come in a single request.
   - *Consequences:*
     - In the budget, the 850-hPa vertical temperature gradient is a centred difference between 925 and 775 hPa, instead of 900 and 800 hPa.
     - Trajectories cannot rise above 400 hPa and are stopped (flagged "domain") at the smaller domain boundary.
     - Items 4 and 5 are otherwise unchanged.
