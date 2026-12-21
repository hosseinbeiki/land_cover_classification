---
title: "T10 - Ablation Study and Sensitivity Analysis"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Draft - Pending Execution"
date: "2026-10-15"

---

# T10 - Ablation Study and Sensitivity Analysis

**Project:** Tehran Land-Cover Classification
**Task ID:** T10
**Version:** v1.0
**Status:** Draft - Pending Execution
**Pre-requisite:** T09 (Baseline Model Training) - Completed
**Protocol Reference:** T03 v1.2

**Assignees:**
- Software: Soheil Azimi
- Validation: Reza Khodadoust
- Formal Analysis: Sepahvand
- Investigation: Ali Ghabakhloo
- Visualization: Reihaneh Khodashenas

---

## 1. Purpose

T10 is the ablation and sensitivity study for the Tehran land-cover
classification project. It addresses the limitations identified in T09
and produces the final Feature Stack, hyperparameters, and model
configuration to be used in the paper.

T10 answers the following questions:

1. Can the baseline models be improved through a more comprehensive
   hyperparameter search?
2. Can the SVM comparison be made fair by using a larger training sample?
3. Which feature groups contribute the most to model performance?
4. Is DEM_elevation redundant given the expanded 29-feature stack?
5. Is the fallback block size (2000 m) optimal?
6. Do Slope and Topographic Texture add value?
7. How can bare_land classification be improved?
8. Are the results robust across different random seeds?

---

## 2. Pre-requisites

T10 is built on the following completed artifacts from T09:

| Artifact | Path | Status |
|----------|------|--------|
| Baseline models | experiments/T09/*.joblib | Available |
| Baseline CV results | experiments/T09/cv_results.json | Available |
| Baseline Test results | experiments/T09/final_test_results.json | Available |
| Feature importance | experiments/T09/feature_importance.csv | Available |
| Spatial blocks | data/processed/spatial_blocks.gpkg | Available |
| Test block IDs | data/processed/test_block_ids.json | Available |
| Feature table | data/processed/class_table_29feat.csv | Available |

**Baseline reference values (from T09):**

| Model | CV Macro F1 | Test Macro F1 |
|-------|-------------|---------------|
| RandomForest | 0.7297 | 0.7817 |
| SVM | 0.6259 | 0.7463 |
| XGBoost | 0.7418 | 0.7919 |

These values serve as the reference for all improvements in T10.

---

## 3. Scope and Constraints

### 3.1 In Scope

- Expanded hyperparameter search for RF, SVM, XGBoost.
- SVM re-training with larger training subsample.
- Feature ablation across 5 hypotheses.
- Block size sensitivity analysis.
- Testing Slope and Topographic Texture as candidate predictors.
- Bare_land improvement strategies.
- Seed sensitivity analysis.

### 3.2 Out of Scope

- Modifying the Independent Test set.
- Modifying the Spatial Block geometry (except for block size sensitivity).
- Adding new data sources.
- Modifying the locked test IDs.
- Introducing new models beyond RF, SVM, XGBoost (may be considered
  in future work).

### 3.3 Constraints

- The validation protocol (T03 v1.2) must not be weakened.
- Spatial blocks must never be split between folds.
- The Independent Test is used only once, at the end of each phase,
  and only for the final model comparison.
- All operations must be reproducible with `RANDOM_SEED = 42`.
- No sampling is applied to validation folds or the Independent Test.

---

## 4. Phase Overview

T10 is organized into 8 sequential phases. Each phase has its own
hypotheses, method, decision rule, and deliverables.

| Phase | Name | Priority | Est. Time |
|-------|------|----------|-----------|
| 1 | Enhanced Hyperparameter Search | Critical | 2-3 h |
| 2 | SVM with Larger Training Sample | Critical | 2-3 h |
| 3 | Feature Ablation (H1-H5) | Critical | 4-6 h |
| 4 | Block Size Sensitivity | High | 3-4 h |
| 5 | Slope and Topographic Texture | High | 2-3 h |
| 6 | Bare_land Improvement | High | 3-4 h |
| 7 | Seed Sensitivity | Medium | 1-2 h |
| 8 | Final Model Selection | Critical | 2-3 h |

Phases 1 and 2 must be completed before Phase 3, because the ablation
study depends on the best hyperparameters and a fair SVM comparison.

---

## 5. Phase 1 - Enhanced Hyperparameter Search

### 5.1 Objective

Expand the hyperparameter search space for all three models to
determine whether the T09 baseline can be improved.

### 5.2 Hypotheses

- H1.1: XGBoost with `max_depth > 4` performs better than the T09
  baseline (`max_depth=4`).
- H1.2: RandomForest with `min_samples_split` and `min_samples_leaf`
  tuned performs better than the T09 baseline.
- H1.3: SVM with `gamma="auto"` or `kernel="linear"` provides a
  competitive alternative.

### 5.3 Search Space

| Model | Parameter | Values |
|-------|-----------|--------|
| RandomForest | n_estimators | [100, 200, 500] |
| RandomForest | max_depth | [10, 20, 30, None] |
| RandomForest | min_samples_split | [2, 5, 10] |
| RandomForest | min_samples_leaf | [1, 2, 4] |
| SVM | C | [0.1, 1.0, 10.0, 100.0] |
| SVM | gamma | ["scale", "auto"] |
| SVM | kernel | ["rbf"] |
| XGBoost | n_estimators | [100, 200, 500] |
| XGBoost | max_depth | [4, 6, 8, 10] |
| XGBoost | learning_rate | [0.05, 0.1, 0.2] |
| XGBoost | subsample | [0.8, 1.0] |
| XGBoost | colsample_bytree | [0.8, 1.0] |

### 5.4 Method

All hyperparameter search is performed inside the inner 5-fold CV of
each outer training fold, using `GridSearchCV` with `scoring="f1_macro"`.
The same block size (2000 m), feature stack (29 features), and
Independent Test (locked) as in T09 are used.

### 5.5 Decision Rule

For each model, adopt the hyperparameters that maximize mean CV Macro F1
across the 5 outer folds. If the improvement over T09 exceeds the
across-fold variability (i.e., improvement > std of Macro F1 across
outer folds), the new hyperparameters are considered a genuine
improvement.

### 5.6 Deliverables

- `experiments/T10/phase1_hyperparameter_search/cv_results.json`
- `experiments/T10/phase1_hyperparameter_search/best_params.json`
- `docs/tasks/T10_Phase1_Report.md`

---

## 6. Phase 2 - SVM with Larger Training Sample

### 6.1 Objective

Address the unfair SVM comparison in T09 (SVM trained on 20,000 samples,
RF and XGBoost on ~96,000 samples) by retraining SVM with 50,000 to
100,000 samples per fold.

### 6.2 Hypotheses

- H2.1: SVM with 50,000 training samples will improve CV Macro F1 by
  more than 0.03 compared to T09 SVM.
- H2.2: SVM with 50,000 training samples may approach XGBoost
  performance.

### 6.3 Method

Using the best SVM hyperparameters from Phase 1, retrain SVM on
50,000 samples per fold. If time permits, also test 100,000 samples.

### 6.4 Decision Rule

- If SVM with 50k samples improves Macro F1 by > 0.03, adopt 50k as the
  new SVM training cap.
- If improvement is marginal (< 0.01), document that SVM is inherently
  limited for this dataset and the T09 results were representative.

### 6.5 Deliverables

- `experiments/T10/phase2_svm_sample/cv_results.json`
- `docs/tasks/T10_Phase2_Report.md`

---

## 7. Phase 3 - Feature Ablation (H1-H5)

### 7.1 Objective

Determine the contribution of individual feature groups to model
performance by systematically removing them from the feature stack.

### 7.2 Hypotheses

- **H1:** DEM_elevation is redundant. Removing it does not reduce
  Macro F1 significantly (< 0.01 drop).
- **H2:** Texture features (NDVI_std, B11_std, B8A_std) are critical.
  Removing them reduces Macro F1 by > 0.03.
- **H3:** Red Edge bands (B5, B6, B7, B8A) affect SVM more than
  tree-based models.
- **H4:** Water/Urban indices (MNDWI, AWEI, IBI) are partially
  redundant given the base NDWI.
- **H5:** A reduced feature set (top 10 by importance) achieves
  comparable performance to the full 29-feature stack.

### 7.3 Feature Sets Under Comparison

| Set | Name | Contents | Count |
|-----|------|----------|-------|
| A | Full baseline | All 29 features | 29 |
| B | No DEM | 29 features minus DEM_elevation | 28 |
| C | No Texture | 29 features minus 3 texture features | 26 |
| D | No Red Edge | 29 features minus 4 red edge bands | 25 |
| E | No Water/Urban | 29 features minus MNDWI, AWEI, IBI | 26 |
| F | Top-10 only | Top 10 features by XGBoost importance | 10 |

### 7.4 Method

Each feature set is evaluated under the exact same nested spatial CV
protocol as T09, using the best hyperparameters from Phase 1 and (for
SVM) the best training cap from Phase 2. Both CV Macro F1 and, for the
final comparison, Test Macro F1 are reported.

### 7.5 Decision Rule

For each hypothesis:

- **H1 accepted** if removing DEM_elevation drops Macro F1 by < 0.01.
  Then DEM_elevation is removed from the final stack.
- **H2 accepted** if removing texture features drops Macro F1 by > 0.03.
  Then texture features are confirmed as critical.
- **H3 accepted** if Red Edge removal affects SVM differently than RF/XGB.
- **H4 accepted** if Water/Urban indices are redundant.
- **H5 accepted** if top-10 features achieve within 0.02 of the full
  29-feature stack.

### 7.6 Deliverables

- `experiments/T10/phase3_ablation/cv_results.json`
- `experiments/T10/phase3_ablation/test_results.json`
- `results/figures/T10_ablation_comparison.png`
- `docs/tasks/T10_Phase3_Report.md`

---

## 8. Phase 4 - Block Size Sensitivity

### 8.1 Objective

Evaluate how block size affects model performance, and determine
whether the fallback block size of 2000 m from T09 is optimal.

### 8.2 Hypotheses

- H4.1: Block sizes between 1000 m and 3000 m provide similar
  performance, indicating robustness.
- H4.2: Block size 5000 m reduces the number of development blocks
  below the structural minimum (7), making it infeasible.

### 8.3 Method

For each candidate block size [1000, 2000, 3000, 5000] m:

1. Rebuild spatial blocks with the candidate size.
2. Reselect the Independent Test using the same deterministic rule.
3. Verify the 20% area criterion and the structural minimum of 7 blocks.
4. Run the best model from Phase 3 under nested spatial CV.
5. Evaluate the final model on the corresponding Independent Test.

### 8.4 Decision Rule

Adopt the block size that:

1. Satisfies all T03 v1.2 constraints (20% area, >= 7 blocks, class
   coverage).
2. Provides competitive or better Macro F1 compared to the 2000 m
   fallback.
3. Produces the lowest CV std (more stable).

### 8.5 Deliverables

- `experiments/T10/phase4_block_size/cv_results.json`
- `results/figures/T10_block_size_sensitivity.png`
- `docs/tasks/T10_Phase4_Report.md`

---

## 9. Phase 5 - Slope and Topographic Texture

### 9.1 Objective

Test whether adding Slope and Topographic Texture (candidate predictors
from T03 v1.2, Group 5 extensions) improves model performance,
especially for bare_land classification.

### 9.2 Hypotheses

- H5.1: Adding Slope improves bare_land F1 by > 0.03.
- H5.2: Adding Topographic Texture (3x3 or 5x5 std of elevation)
  improves bare_land F1 by > 0.02.

### 9.3 Method

Slope and Topographic Texture are computed from the Copernicus DEM
GLO-30 following the T03 v1.2 rules (Section 12). They are added to
the best feature set from Phase 3.

The 3x3 and 5x5 window sizes are both tested as a sensitivity check.

### 9.4 Decision Rule

- If both features improve Macro F1 by > 0.02 without reducing CV
  stability, adopt them.
- If only Slope improves, adopt Slope only.
- If neither improves, document as not adopted and report as a
  limitation.

### 9.5 Deliverables

- `experiments/T10/phase5_slope_texture/cv_results.json`
- `docs/tasks/T10_Phase5_Report.md`

---

## 10. Phase 6 - Bare_land Improvement

### 10.1 Objective

Improve bare_land classification, which had the lowest F1 (0.42-0.49)
in T09 despite moderate recall.

### 10.2 Strategies

1. **Additional texture features:** Test 7x7 windows, or different
   statistics (mean, range, entropy).
2. **Spectral unmixing proxies:** Add endmember-based indices.
3. **Spatial post-processing:** Apply majority filter or
   morphological smoothing to reduce false positives.
4. **Reference data quality check:** Re-examine bare_land reference
   samples for mislabeled pixels.

### 10.3 Method

Each strategy is tested independently under the same CV protocol. The
best combination is reported.

### 10.4 Decision Rule

Adopt any strategy that improves bare_land F1 by > 0.05 without
reducing Macro F1 or stability.

### 10.5 Deliverables

- `experiments/T10/phase6_bareland/cv_results.json`
- `results/figures/T10_bareland_improvement.png`
- `docs/tasks/T10_Phase6_Report.md`

---

## 11. Phase 7 - Seed Sensitivity

### 11.1 Objective

Verify that the final model is robust to random seed variation, as
required by Q1 standards.

### 11.2 Method

Run the final model with `RANDOM_SEED = 42, 123, 2024`. Report
mean and std of Macro F1 across seeds.

### 11.3 Decision Rule

- If std across seeds < 0.01, the model is considered stable.
- If std > 0.02, investigate the cause.

### 11.4 Deliverables

- `experiments/T10/phase7_seed_sensitivity/cv_results.json`
- `docs/tasks/T10_Phase7_Report.md`

---

## 12. Phase 8 - Final Model Selection

### 12.1 Objective

Combine all findings from Phases 1-7 into a final model and feature
stack specification for the paper.

### 12.2 Final Selection Criteria

The final model and feature stack must satisfy:

1. Best Macro F1 on Independent Test (primary metric).
2. Competitive CV stability (low std across folds).
3. Reasonable training time (production feasibility).
4. Interpretable feature set (justified by ablation results).

### 12.3 Deliverables

- `docs/tasks/T10_Results.md` - full report
- `experiments/T10_Final/` - final model, results, metadata
- `results/figures/T10_final_comparison.png`
- Updated `configs/config.yaml` with final feature stack and
  hyperparameters
- Updated `T03-v3.md` if any protocol decisions are revised

---

## 13. Global Decision Rules

The following decision rules apply across all phases:

1. **Statistical significance of improvements:** An improvement is
   considered meaningful only if it exceeds the across-fold standard
   deviation of the metric.
2. **No leakage:** All sampling, scaling, and feature selection must be
   fitted on training folds only.
3. **Independent Test usage:** The Independent Test is used only for
   final model comparison within each phase, never for tuning.
4. **Reproducibility:** All experiments record the exact configuration,
   random seed, and environment.
5. **Documentation:** Every phase produces a dedicated report and a
   JSON results file.

---

## 14. Metrics

Primary metric across all phases:

- **Macro F1** on Independent Test.

Secondary metrics:

- CV Macro F1 (mean and std across outer folds).
- Accuracy.
- Macro Precision.
- Macro Recall.
- Per-class precision, recall, F1.
- Confusion Matrix.

---

## 15. Expected Outcomes

By the end of T10, the project will have:

1. A comprehensive hyperparameter search for each model.
2. A fair comparison between SVM and tree-based models.
3. A feature-stack decision justified by ablation.
4. A block-size decision justified by sensitivity analysis.
5. A clear answer to whether Slope and Topographic Texture add value.
6. An improvement or documented limitation for bare_land.
7. A robust final model verified across multiple seeds.
8. A finalized Feature Stack and hyperparameters ready for the paper.

---

## 16. Acceptance Criteria

| Criterion | Phase |
|-----------|-------|
| Enhanced hyperparameter search completed | 1 |
| SVM retrained with larger sample | 2 |
| All 5 ablation hypotheses tested (H1-H5) | 3 |
| Block size sensitivity across 4 sizes | 4 |
| Slope and Topographic Texture tested | 5 |
| Bare_land improvement strategies tested | 6 |
| Seed sensitivity across 3 seeds | 7 |
| Final model and feature stack documented | 8 |
| T03 revised to v3 if needed | 8 |

---

## 17. Dependencies

| Dependency | Status |
|------------|--------|
| T02 - Data & Resource Acquisition | Completed |
| T03 v1.2 - Validation Protocol | Approved |
| T06 - Feature Stack | Completed |
| T08 - EDA and Pilot Feature Engineering | Completed |
| T09 - Baseline Model Training | Completed |
| T10 - This task | In progress |

---

## 18. Reproducibility

All experiments record:

- Protocol version (T03 v1.2)
- Feature stack version (v2.0 with 29 features, updated in Phase 3 if
  applicable)
- Spatial block configuration (block size, test IDs, buffer IDs)
- Variogram parameters (range, model, subsampling method)
- Outer and inner CV fold configuration
- Sampling method and caps
- Hyperparameter search space
- Selected hyperparameters
- Evaluation metrics (CV and Test)
- Software and environment information
- `RANDOM_SEED = 42`

---

## 19. Handover and Integration

### 19.1 To Visualization (Reihaneh Khodashenas)

- Ablation comparison plot.
- Block size sensitivity plot.
- Bare_land improvement plot.
- Final model comparison plot.

### 19.2 To Formal Analysis (Sepahvand)

- Statistical significance tests across phases.
- Feature importance for the final model.
- Documentation of decision rationale.

### 19.3 To Validation (Reza Khodadoust)

- Verify all decision rules were followed.
- Verify Independent Test was used only for final evaluation.
- Verify no leakage in sampling, scaling, or feature selection.
- Review all phase reports.

### 19.4 To Investigation (Ali Ghabakhloo)

- Cross-check final feature stack with literature.
- Review bare_land improvement strategies.
- Review block size decision.

### 19.5 To Paper Draft

- Phase 1-8 reports become the Methods section.
- Ablation results become the Results section.
- Limitations are reported transparently.

---

## 20. Status Tracking

### Phase 1 - Enhanced Hyperparameter Search
- [ ] Search space defined
- [ ] GridSearchCV completed for RF
- [ ] GridSearchCV completed for SVM
- [ ] GridSearchCV completed for XGBoost
- [ ] Best parameters selected and documented

### Phase 2 - SVM with Larger Training Sample
- [ ] 50k sample run completed
- [ ] Comparison with T09 documented

### Phase 3 - Feature Ablation
- [ ] Set A (Full) evaluated
- [ ] Set B (No DEM) evaluated
- [ ] Set C (No Texture) evaluated
- [ ] Set D (No Red Edge) evaluated
- [ ] Set E (No Water/Urban) evaluated
- [ ] Set F (Top-10) evaluated
- [ ] H1-H5 decision documented

### Phase 4 - Block Size Sensitivity
- [ ] 1000 m evaluated
- [ ] 2000 m evaluated
- [ ] 3000 m evaluated
- [ ] 5000 m evaluated (or infeasibility documented)
- [ ] Final block size selected

### Phase 5 - Slope and Topographic Texture
- [ ] Slope computed and added
- [ ] Topographic Texture (3x3) computed and added
- [ ] Topographic Texture (5x5) computed and added
- [ ] Decision documented

### Phase 6 - Bare_land Improvement
- [ ] Strategy 1 evaluated
- [ ] Strategy 2 evaluated
- [ ] Strategy 3 evaluated
- [ ] Strategy 4 evaluated
- [ ] Best combination selected

### Phase 7 - Seed Sensitivity
- [ ] Seed 42 evaluated
- [ ] Seed 123 evaluated
- [ ] Seed 2024 evaluated
- [ ] Stability documented

### Phase 8 - Final Model Selection
- [ ] Final model selected
- [ ] Final feature stack documented
- [ ] Final hyperparameters recorded
- [ ] T10_Results.md written
- [ ] T03-v3 prepared if needed
- [ ] config.yaml updated

---

## 21. Change Log

| Version | Date | Change |
|---------|------|--------|
| v1.0 | 2026-10-15 | Complete rewrite. Replaces the outdated T04 draft. |
| v0.1 | 2026-09-11 | Original draft (obsolete). |
