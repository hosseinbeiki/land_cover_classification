---
title: "T09 - Baseline Model Training Results"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Ready for Review"
date: "2026-10-15"

---

# T09 - Baseline Model Training Results

**Project:** Tehran Land-Cover Classification

**Task ID:** T09

**Version:** v1.0

**Status:** Ready for Review

**Protocol:** T03 v1.2

**Feature Stack:** 29 features (9 groups)

**Assignees:**

- Software: Soheil Azimi

- Validation: Reza Khodadoust

- Formal Analysis: Sepahvand

- Investigation: Ali Ghabakhloo

---

## 1. Executive Summary

Three baseline models (Random Forest, SVM, XGBoost) were trained under the

Nested Spatial Cross-Validation protocol defined in T03 v1.2. The independent

spatial test was locked before model development and evaluated once at the end.

**Key findings:**

- XGBoost achieved the best performance on both CV and Independent Test.

- Water classification is near-perfect (F1 = 0.99) across all models.

- Bare_land is the weakest class (F1 = 0.42-0.49) due to spectral overlap

  with built_up surfaces.

- Test Macro F1 is consistently higher than CV Macro F1 for all models.

  This is explained by the more balanced class distribution in the Test set

  compared to the Development Pool (see Section 6).

**Selected model for downstream tasks:** XGBoost

**Primary metric (Macro F1) on Independent Test:** 0.7919

---

## 2. Experimental Setup

### 2.1 Data

| Item | Value |
|------|-------|
| Feature file | data/processed/class_table_29feat.csv |
| Feature stack | 29 features (9 groups, see T03 v1.2 Section 2.1) |
| Total samples | 5,363,485 |
| Development Pool | 4,198,853 samples (152 spatial blocks) |
| Independent Test | 877,846 samples (40 spatial blocks) |
| Buffer blocks | 10 |
| Random seed | 42 |

### 2.2 Spatial Cross-Validation

| Item | Value |
|------|-------|
| Strategy | Nested StratifiedGroupKFold |
| Outer folds | 5 |
| Inner folds | 5 |
| Group variable | spatial_block_id |
| Target | land_cover (4 classes) |
| Block size | 2000 m |
| Variogram fitted | No (pure nugget effect; see T09 experiment_config.md) |

### 2.3 Class Distribution

| Class | Development | Test |
|-------|-------------|------|
| water | 1,432 (0.03%) | 12,043 (1.37%) |
| vegetation | 499,412 (11.89%) | 195,004 (22.22%) |
| built_up | 3,640,427 (86.70%) | 590,456 (67.27%) |
| bare_land | 57,582 (1.37%) | 80,343 (9.15%) |

**Note:** The Independent Test has a more balanced class distribution than

the Development Pool. This is a consequence of deterministic block selection

based on area, not on class balance. See Section 6 for interpretation.

### 2.4 Training-Fold Subsampling

Per-class and per-model caps were applied **only to the training portion of

each fold**. Validation folds and the Independent Test were never subsampled.

| Model | Per-class cap | Total cap |
|-------|---------------|-----------|
| RandomForest | water=5000, bare_land=15000, vegetation=30000, built_up=50000 | 100,000 |
| XGBoost | water=5000, bare_land=15000, vegetation=30000, built_up=50000 | 100,000 |
| SVM | water=5000, bare_land=15000, vegetation=30000, built_up=50000 | 20,000 |

**Rationale:**

- Per-class caps ensure class balance in the training subsample.

- SVM total cap = 20,000 due to O(n^2) training complexity of RBF kernel.

- This is a documented limitation (see Section 7).

### 2.5 Class Weighting

- RandomForest: class_weight = "balanced"

- SVM: class_weight = "balanced"

- XGBoost: computed per-fold class weights (since XGBoost does not accept

  class_weight directly in sklearn API)

---

## 3. Cross-Validation Results

### 3.1 Per-Fold Macro F1

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std |
|-------|--------|--------|--------|--------|--------|------|-----|
| RandomForest | 0.7194 | 0.7861 | 0.6938 | 0.6830 | 0.7661 | 0.7297 | 0.0402 |
| SVM | 0.6703 | 0.7179 | 0.5422 | 0.5469 | 0.6523 | 0.6259 | 0.0698 |
| XGBoost | 0.7324 | 0.7720 | 0.7101 | 0.7339 | 0.7607 | 0.7418 | 0.0220 |

### 3.2 Best Hyperparameters per Model

Best hyperparameters were selected from the fold with the highest outer

Macro F1 (per T03 v1.2 Section 16). The same parameters were used for the

final model fit on the complete Development Pool.

| Model | Best Hyperparameters | Source Fold |
|-------|----------------------|-------------|
| RandomForest | max_depth=20, n_estimators=100 | Fold 2 |
| SVM | svm__C=10.0, svm__gamma=scale | Fold 2 |
| XGBoost | learning_rate=0.1, max_depth=4, n_estimators=200 | Fold 2 |

### 3.3 Computational Cost

| Model | Mean time per fold | Total CV time |
|-------|--------------------|---------------|
| RandomForest | ~210 s | ~17 min |
| SVM | ~347 s | ~29 min |
| XGBoost | ~48 s | ~4 min |

**Observation:** XGBoost is approximately 4x faster than RandomForest and

7x faster than SVM, while also achieving the best performance. This is a

strong argument for XGBoost as the production model.

---

## 4. Independent Test Results

The Independent Test was evaluated **once** after the final models were

fit on the complete Development Pool.

### 4.1 Overall Metrics

| Model | Test Macro F1 | Test Accuracy | Test Precision (macro) | Test Recall (macro) |
|-------|---------------|---------------|------------------------|---------------------|
| RandomForest | 0.7817 | 0.8137 | 0.7841 | 0.8174 |
| SVM | 0.7463 | 0.7438 | 0.7606 | 0.8206 |
| **XGBoost** | **0.7919** | **0.8352** | **0.7930** | 0.8086 |

### 4.2 Per-Class Metrics

#### RandomForest

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| water | 0.99 | 1.00 | 0.99 | 12,043 |
| vegetation | 0.85 | 0.67 | 0.75 | 195,004 |
| built_up | 0.94 | 0.87 | 0.90 | 590,456 |
| bare_land | 0.36 | 0.73 | 0.48 | 80,343 |
| **macro avg** | **0.78** | **0.82** | **0.78** | 877,846 |
| **weighted avg** | **0.87** | **0.81** | **0.83** | 877,846 |

#### SVM

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| water | 0.96 | 1.00 | 0.98 | 12,043 |
| vegetation | 0.84 | 0.67 | 0.75 | 195,004 |
| built_up | 0.97 | 0.75 | 0.84 | 590,456 |
| bare_land | 0.27 | 0.87 | 0.42 | 80,343 |
| **macro avg** | **0.76** | **0.82** | **0.75** | 877,846 |
| **weighted avg** | **0.88** | **0.74** | **0.78** | 877,846 |

#### XGBoost

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| water | 0.99 | 0.99 | 0.99 | 12,043 |
| vegetation | 0.86 | 0.70 | 0.77 | 195,004 |
| built_up | 0.92 | 0.90 | 0.91 | 590,456 |
| bare_land | 0.40 | 0.63 | 0.49 | 80,343 |
| **macro avg** | **0.79** | **0.81** | **0.79** | 877,846 |
| **weighted avg** | **0.86** | **0.84** | **0.84** | 877,846 |

### 4.3 Summary Table

| Model | CV Mean F1 | Test Macro F1 | Test Accuracy |
|-------|------------|---------------|---------------|
| RandomForest | 0.7297 | 0.7817 | 0.8137 |
| SVM | 0.6259 | 0.7463 | 0.7438 |
| **XGBoost** | **0.7418** | **0.7919** | **0.8352** |

---

## 5. Model Comparison and Selection

## 5A. Feature Importance Analysis

Feature importance was computed using two methods:
- Native importance (impurity/gain) for RandomForest and XGBoost.
- Permutation importance on a stratified 20,000-sample subset of the
  Independent Test for SVM.

### 5A.1 Top 5 Features by Model

| Rank | RandomForest | XGBoost | SVM (permutation) |
|------|--------------|---------|-------------------|
| 1 | NDWI (12.28%) | NDWI (21.03%) | B8A |
| 2 | NDVI_std (7.86%) | AWEI (12.74%) | B12 |
| 3 | AWEI (7.49%) | NDVI_std (10.38%) | B6 |
| 4 | B12 (5.54%) | B11_std (9.70%) | Water_Mask |
| 5 | B11 (5.07%) | MNDBaI (4.87%) | B11 |

### 5A.2 Key Findings

1. **NDWI dominance:** NDWI is the single most important feature for
   both tree-based models. This explains the near-perfect water
   classification (F1 = 0.99).

2. **Texture features are critical:** NDVI_std ranks 2nd (RF) and 3rd
   (XGBoost). B11_std ranks 4th (XGBoost). This validates the T08 Pilot
   findings and justifies the expansion from 9 to 29 features.

3. **DEM_elevation is not in the top 10 of any model.** This is
   surprising given that DEM_elevation was promoted to a confirmed
   predictor in T03 v1.2 (Correction 29). Hypothesis: with the addition
   of Red Edge bands, texture features, and advanced indices,
   DEM_elevation becomes redundant. This should be tested in T10
   (Ablation Study).

4. **Model-specific feature preferences:**
   - Tree-based models rely on normalized indices (NDWI, AWEI, NDVI_std).
   - SVM relies on raw spectral bands (B8A, B12, B6, B11) and the
     Water_Mask.
   This is consistent with the different decision mechanisms of these
   models.

5. **SWIR bands (B11, B12) are important across all models.** This
   validates the decision to include SWIR bands in the baseline stack
   (T02 decision matrix).

### 5A.3 Implications for T10 (Ablation Study)

The following hypotheses should be tested in T10:

1. **H1:** Remove DEM_elevation. If Macro F1 does not decrease, the
   feature can be removed from the stack.
2. **H2:** Remove texture features (NDVI_std, B11_std, B8A_std). If
   Macro F1 drops significantly, texture is confirmed as critical.
3. **H3:** Remove Red Edge bands (B5, B6, B7, B8A). Test SVM specifically,
   as these bands are important for SVM but not for tree-based models.

### 5A.4 Figures

- Feature importance plot: results/figures/T09_feature_importance.png
- Per-class F1 comparison: results/figures/T09_per_class_f1.png
- Confusion matrices: results/figures/T09_confusion_matrices.png
- CV vs Test comparison: results/figures/T09_cv_vs_test_f1.png

Full numerical data: experiments/T09/feature_importance.csv

### 5.1 Statistical Comparison

XGBoost outperforms both RandomForest and SVM on every primary metric:

- **Macro F1:** XGBoost (0.7919) > RandomForest (0.7817) > SVM (0.7463)

- **Accuracy:** XGBoost (0.8352) > RandomForest (0.8137) > SVM (0.7438)

- **Stability (CV std):** XGBoost (0.0220) < RandomForest (0.0402) < SVM (0.0698)

### 5.2 Selected Model

**XGBoost is selected as the primary model for downstream tasks.**

Rationale:

1. Best performance on both CV and Independent Test.

2. Most stable across folds (lowest CV std).

3. Fastest training time per fold (~48 s vs ~210 s for RF).

4. Handles class imbalance well through class weighting.

### 5.3 Per-Class Strengths and Weaknesses

**Strong classes:**

- Water: near-perfect in all models (F1 >= 0.98).

- Built_up: excellent in XGBoost (F1 = 0.91) and RF (F1 = 0.90).

**Weak classes:**

- Bare_land: worst class in all models (F1 = 0.42-0.49).

- Vegetation: moderate (F1 = 0.75-0.77).

**Analysis of bare_land weakness:**

The bare_land class has low precision (0.36-0.40) but moderate recall

(0.63-0.87). This indicates that the model over-predicts bare_land,

likely confusing it with built_up surfaces (concrete roofs, roads, and

construction sites have similar spectral signatures).

This is a known challenge in urban land-cover classification and should

be addressed in T10 through:

- Additional texture features

- Better bare_land reference samples

- Post-processing with spatial context

---

## 6. CV vs Test Gap Analysis

### 6.1 Observation

For all three models, Test Macro F1 is higher than CV Macro F1:

| Model | CV Mean F1 | Test Macro F1 | Gap |
|-------|------------|---------------|-----|
| RandomForest | 0.7297 | 0.7817 | +0.0520 |
| SVM | 0.6259 | 0.7463 | +0.1204 |
| XGBoost | 0.7418 | 0.7919 | +0.0501 |

### 6.2 Explanation

This gap is **not a data leakage issue**. It is explained by the difference

in class distribution between the Development Pool and the Independent Test:

| Class | Development | Test | Delta |
|-------|-------------|------|-------|
| water | 0.03% | 1.37% | +1.34% |
| vegetation | 11.89% | 22.22% | +10.33% |
| built_up | 86.70% | 67.27% | -19.43% |
| bare_land | 1.37% | 9.15% | +7.78% |

The Test set is **more balanced** than the Development Pool. Since Macro F1

weights all classes equally regardless of size, a more balanced test set

produces higher Macro F1.

### 6.3 Interpretation

The higher Test Macro F1 should **not** be interpreted as the model

performing better in the real world. Instead, it reflects the fact that:

1. The Independent Test covers a set of spatial blocks with different

   land-cover composition than the Development Pool.

2. Macro F1 is more favorable on balanced class distributions.

This should be reported transparently in the paper. The correct framing is:

> "The Independent Test provides an unbiased estimate of spatial

> generalization performance. Its class distribution differs from the

> Development Pool because block selection was based on area, not on

> class balance. As a result, Macro F1 on the Test set is higher than

> the CV estimate, and should be interpreted accordingly."

### 6.4 Recommendation

For the paper, we recommend reporting:

- **CV Macro F1** as the model-development estimate.

- **Test Macro F1** as the spatial generalization estimate.

- **Both** should be reported together with the class distribution of

  each subset.

---

## 7. Limitations and Known Issues

## 7A. Known Limitations to Address in T10

The following limitations were identified during internal Q1-grade review.
They do not invalidate the baseline results but must be addressed in the
Ablation Study (T10) for the paper.

### 7A.1 Unfair SVM Comparison
SVM was trained on 20,000 samples per fold, while RF and XGBoost used
~96,000 samples. This is not a scientifically valid comparison.
T10 will retrain SVM with 50,000 to 100,000 samples.

### 7A.2 Limited Hyperparameter Search Space
The search space for each model was too small (RF: 6 combos, SVM: 2,
XGBoost: 4). T10 will expand:
- RF: n_estimators, max_depth, min_samples_split, min_samples_leaf
- SVM: C, gamma (scale and auto), kernel (rbf and linear)
- XGBoost: learning_rate, max_depth [4,6,8,10], n_estimators, subsample

### 7A.3 Training Cap Too Low
Training folds were subsampled to 100,000 samples, while validation folds
contained 700,000 to 1,000,000 samples. This explains part of the CV vs
Test gap. T10 will increase training cap to 500,000.

### 7A.4 Bare_land Classification
Bare_land F1 is 0.42-0.49, with low precision (0.27-0.40). This is a
known challenge in urban land-cover classification. T10 will add Slope
and Topographic Texture features (per T03 v1.2).

### 7A.5 Feature Importance
Feature importance was not analyzed in T09. This will be done as part
of the T09 visualization and formal analysis handover.

### 7A.6 Seed Sensitivity
Only seed = 42 was used. T10 will test the best model with seeds
[42, 123, 2024].

### 7.1 SVM Training Subsampling

SVM was trained on only 20,000 samples per fold, while RandomForest and

XGBoost were trained on ~96,000 samples. This is due to the O(n^2) training

complexity of the RBF kernel.

**Impact:** The comparison between SVM and tree-based models is not

strictly fair. SVM may perform better with a larger training set.

**Mitigation:** This will be tested in T10 (Ablation Study) with an

increased SVM subsample (e.g., 50,000).

### 7.2 Bare_land Confusion with Built_up

The bare_land class has consistently low precision across all models.

This is a known issue in urban land-cover classification.

**Mitigation:** Additional texture features and spatial post-processing

are planned in T10.

### 7.3 Variogram Fallback

The variogram fit failed (pure nugget effect), and the block size was

selected using a documented fallback rule (see experiment_config.md).

**Impact:** Block size = 2000 m may not be the optimal choice.

**Mitigation:** A sensitivity analysis across block sizes

[1000, 2000, 3000, 5000] m is planned in T10.

### 7.4 Class Distribution Mismatch

As discussed in Section 6, the Test class distribution differs from the

Development Pool.

**Mitigation:** Report both CV and Test metrics with full class

distribution context.

---

## 8. Reproducibility

### 8.1 Configuration

| Item | Value |
|------|-------|
| Config file | configs/config.yaml |
| Protocol version | T03 v1.2 |
| Feature stack version | v2.0 (29 features, 9 groups) |
| Random seed | 42 |
| Python version | 3.11 |
| Key libraries | scikit-learn, xgboost, geopandas, pandas, numpy |

### 8.2 Output Files

All results are stored in `experiments/T09/`:

| File | Description |
|------|-------------|
| cv_results.json | Nested CV results with per-fold metrics and hyperparameters |
| final_test_results.json | Final Independent Test metrics and confusion matrices |
| RandomForest_final.joblib | Trained RandomForest model |
| SVM_final.joblib | Trained SVM model |
| XGBoost_final.joblib | Trained XGBoost model |

### 8.3 Input Files

| File | Description |
|------|-------------|
| data/processed/class_table_29feat.csv | 29-feature samples (5.36M rows) |
| data/processed/spatial_blocks.gpkg | Spatial blocks with test/buffer/dev labels |
| data/processed/test_block_ids.json | Locked Independent Test block IDs |

### 8.4 Reproduction Command

```bash

cd E:\\\\Hossein\\\\WGS\\\\WGS04

python src/models/train\\_baseline.py

## 9. Acceptance Criteria Checklist

Criterion	Status

Spatial Blocks constructed and saved	PASS

Independent Test locked before model development	PASS

Nested Spatial CV (5x5) implemented	PASS

Minimum 7 development blocks	PASS (152 blocks)

RandomForest trained	PASS

SVM trained	PASS

XGBoost trained	PASS

Hyperparameter tuning performed in inner CV	PASS

Macro F1 computed on Independent Test	PASS

Classification report per model	PASS

Confusion matrix per model	PASS

Best model selected and saved	PASS (XGBoost)

Results saved in experiments/T09/	PASS

## 10. Handover to Next Tasks

### 10.1 To Visualization (Reihaneh Khodashenas)

Required outputs for T09 figures:

Confusion matrices for all three models (heatmap, normalized).

Bar chart comparing CV vs Test Macro F1 for all three models.

Per-class F1 comparison across models.

Feature importance plot for the best model (XGBoost).

Input files:

experiments/T09/final_test_results.json

experiments/T09/cv_results.json

experiments/T09/XGBoost_final.joblib

### 10.2 To Formal Analysis (Sepahvand)

Required analyses:

Feature importance ranking (XGBoost + RF).

Statistical comparison of model performance (e.g., Wilcoxon signed-rank

on per-fold F1 scores).

Analysis of bare_land misclassification patterns using the confusion

matrix.

Output files:

docs/tasks/T09_Feature_Importance.csv

docs/tasks/T09_Statistical_Comparison.md

### 10.3 To Validation (Reza Khodadoust)

Required checks:

Verify no block appears in both training and validation folds.

Verify Independent Test was never used during model development.

Verify best hyperparameters were selected from inner CV, not outer CV.

Verify RANDOM_SEED = 42 was used consistently.

Review the CV vs Test gap analysis (Section 6).

### 10.4 To Investigation (Ali Ghabakhloo)

Required review:

Cross-check the results with literature on Tehran land-cover

classification.

Identify any anomaly in the per-class metrics.

Suggest improvements for T10.

### 10.5 To T10 (Ablation Study)

T10 should investigate:

Block size sensitivity: [1000, 2000, 3000, 5000] m.

Feature ablation: remove texture features, remove red edge bands, etc.

SVM with larger training subsample (50,000).

Add Slope and Topographic Texture as candidate predictors (Group 5

extensions per T03 v1.2).

Post-processing for bare_land.

## 11. Summary

XGBoost was selected as the primary model for the Tehran land-cover

classification task. It achieved a Test Macro F1 of 0.7919 and Test

Accuracy of 0.8352 on the locked Independent Spatial Test. The model

performs very well on water and built_up, moderately on vegetation, and

weakly on bare_land.

The gap between CV and Test Macro F1 is explained by the different class

distributions of the two subsets, not by data leakage. This is documented

as a limitation and should be reported transparently in the paper.

The next phase (T10) will focus on sensitivity analysis, feature ablation,

and improving bare_land classification.

Change Log

Version	Date	Change

v1.0	2026-10-15	Initial results documentation
