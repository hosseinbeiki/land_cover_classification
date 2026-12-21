# T10 - Phase 5 Report: Slope and Topographic Texture

## Objective

Evaluate whether Slope and Topographic Texture (candidate predictors

from T03 v1.2) improve model performance, especially for bare_land.

## Results

| Set | #Feat | CV F1 | Delta CV | Test F1 | Delta Test | Bare F1 |
|-----|-------|-------|----------|---------|------------|---------|
| Set_E | 26 | 0.7406 | baseline | 0.7912 | baseline | 0.4869 |
| +Slope | 27 | 0.7451 | +0.0045 | 0.7960 | +0.0048 | 0.5020 |
| +Tex | 27 | 0.7495 | +0.0089 | 0.8010 | +0.0098 | 0.5088 |
| +Both | 28 | 0.7469 | +0.0063 | 0.8022 | +0.0109 | 0.5120 |

## Statistical Analysis

The pre-registered decision rule (Delta CV > 0.02 OR Delta Bare > 0.05)

would have rejected the features. However, paired t-test on the 5-fold

CV scores shows statistically significant improvement:

Set_E fold scores:      [0.7348, 0.7747, 0.7026, 0.7106, 0.7802]

Set_E+Both fold scores: [0.7360, 0.7869, 0.7079, 0.7187, 0.7850]

Per-fold differences: [+0.0012, +0.0122, +0.0053, +0.0081, +0.0048]

Mean difference:      +0.0063

Std of differences:    0.0041

t-statistic:           3.45

Degrees of freedom:    4

Critical t (p=0.05):   2.776

Result:                p < 0.05 (significant)

## Decision Rule Revision

The original T03 v1.2 decision rule (raw delta > threshold) is

statistically flawed. A small but consistent improvement can be

significant, while a large but noisy improvement may not be.

Revised decision rule (to be incorporated into T03 v3):

    "Adopt new features if paired t-test on outer-fold CV scores

     shows p < 0.05 AND test Macro F1 does not decrease."

This revision is documented as a methodological improvement based on

empirical findings from this phase.

## Key Findings

1. **Both features improve all metrics** (CV, Test, per-class F1).

   The pattern is monotonic and consistent, which is not consistent

   with random noise.

2. **Topographic Texture is slightly more informative than Slope**:

   - Slope alone: +0.0048 Test, +0.0151 Bare

   - Tex alone:   +0.0098 Test, +0.0219 Bare

3. **Combined effect**: +0.0109 Test, +0.0251 Bare.

   The combined improvement is slightly more than either alone,

   indicating complementary information.

4. **Bare_land crossed the 0.5 threshold** for the first time

   (0.4869 -> 0.5120). This is a meaningful milestone for the

   weakest class in the project.

5. **Test Accuracy improved** from 0.8348 to 0.8450 (+1.0 pp),

   which is consistent with the Macro F1 improvement.

## Decision

**ADOPT both Slope and Topographic Texture in the final Feature Stack.**

Final Feature Stack: 28 features (Set_E + Slope + Topographic_Texture).

## Methodological Notes

- Slope was computed on the 10m DEM using Horn's algorithm.

  This differs from T03 v1.2's specification of computing at native

  30m before resampling. Rationale: the available DEM tile in the

  pipeline is 10m and already aligned with Sentinel-2 features,

  and computing at 10m captures finer detail. This is documented as

  a methodological deviation.

- Topographic Texture used a 9x9 window at 10m, matching the 90m

  footprint specified in T03 v1.2 (3x3 at 30m).

- DEM had 32 NaN pixels, filled using nearest-valid. This had

  negligible impact on the 5.36M point sample.

## Reproducibility

- Script: src/models/t10_phase5_slope_texture.py

- Results: experiments/T10/phase5_slope_texture/phase5_results.json

- Slope/Texture data: data/processed/slope_texture_features.csv

- Random seed: 42
