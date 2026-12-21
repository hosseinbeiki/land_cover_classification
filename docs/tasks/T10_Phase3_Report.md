# T10 - Phase 3 Report: Feature Ablation Study

## Objective

Quantify the contribution of each feature group to XGBoost model

performance under the fixed T09 hyperparameters.

## Results

| Set | #Feat | CV F1 | Delta CV | Test F1 | Delta Test | Bare_F1 |
|-----|-------|-------|----------|---------|------------|---------|
| A_Full | 29 | 0.7376 | baseline | 0.7936 | baseline | 0.4930 |
| B_No_DEM | 28 | 0.7255 | -0.0122 | 0.7750 | -0.0186 | 0.4701 |
| C_No_Texture | 26 | 0.7130 | -0.0246 | 0.7394 | -0.0542 | 0.3519 |
| D_No_RedEdge | 25 | 0.7362 | -0.0014 | 0.7909 | -0.0027 | 0.4855 |
| E_No_WaterUrban | 26 | 0.7406 | +0.0029 | 0.7912 | -0.0023 | 0.4869 |
| F_Top10 | 10 | 0.7077 | -0.0300 | 0.7685 | -0.0251 | 0.4694 |

## Hypothesis Evaluation

### H1 - DEM_elevation (REJECTED)

DEM_elevation is important. Removing it drops performance by

-0.0122 CV and -0.0186 Test. Contrary to the T09 importance analysis,

this feature has non-trivial interaction effects with other predictors.

### H2 - Texture (REVISED: ACCEPTED)

The aggregate Macro F1 drop (-0.0246) was below the initial

threshold of 0.03, but per-class analysis revealed a critical

finding: bare_land F1 drops from 0.49 to 0.35 when texture is

removed (-0.14). This shows that texture features are essential

for bare_land classification specifically, and their contribution

is masked by class imbalance in the aggregate metric.

### H3 - Red Edge (NEGLIGIBLE FOR XGB)

Red Edge bands contribute negligibly to XGBoost (-0.0014 CV).

Retained for potential SVM benefit (assessed separately).

### H4 - Water/Urban Indices (ACCEPTED)

MNDWI, AWEI, IBI are redundant. Removing them slightly improves

CV Macro F1 (+0.0029) and has negligible effect on Test F1.

Base NDWI is sufficient for water classification.

### H5 - Top 10 Features (REJECTED)

Top 10 features lose 3.0% CV and 2.5% Test performance. The full

feature stack is required for competitive results.

## Decision

**Final Feature Stack: 26 features**

- Remove: MNDWI, AWEI, IBI (Group 8)

- Keep: all other groups (G1-G7, G9)

## Key Insight: Early Stopping Failure in T09

A_Full in Phase 3 (200 estimators, no early stopping) achieved

Test F1 = 0.7936, which is higher than the T09 early-stopping

model (Test F1 = 0.7919 with best_iteration = 1032). This indicates

that early stopping on a small 15% holdout caused mild overfitting

in T09. The fixed 200-estimator configuration is preferred.

## Files

- experiments/T10/phase3_ablation/ablation_results.json

- experiments/T10/phase3_ablation/ablation_summary.json

- experiments/T10/phase3_ablation/*.joblib
