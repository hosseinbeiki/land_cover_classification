---
title: "Validation Protocol"
project: "Tehran Land-Cover Classification"
version: "v1.2"
status: "Approved"
date: "2026-10-09"

---

# Validation Protocol

**Project:** Tehran Land-Cover Classification  

**Version:** Integrated Revision — Operational  

**Date:** 2026-10-09

## Table of Contents

- [Purpose](#purpose)

- [Dataset \& Feature Scope](#dataset--feature-scope)

- [Train / Validation / Test Strategy](#overall-train--validation--test-strategy)

- [Independent Spatial Test](#independent-spatial-test)

- [Spatial Dependency \& Leakage](#spatial-dependency-and-leakage)

- [Spatial Block Design](#spatial-block-design)

- [Nested Cross-Validation](#final-cross-validation-strategy)

- [Operational Fold Rules](#number-of-folds-and-operational-acceptance-rules)

- [Preprocessing Roadmap](#integrated-preprocessing-roadmap)

- [Reference Data](#reference-data-construction)

- [Sampling \& Imbalance](#reference-polygon-and-sampling-strategy)

- [Fold-wise Preprocessing](#fold-wise-preprocessing)

- [Hyperparameter Tuning \& Model Selection](#hyperparameter-tuning)

- [Final Model \& Independent Test](#final-model-and-independent-test)

- [End-to-End Workflow](#end-to-end-workflow)

- [Reproducibility](#experiment-reproducibility-requirements)

- [Pre-Run Checklist](#mandatory-pre-run-validation-checklist)

- [Decision Summary](#protocol-decision-summary)

- [Statistical Interpretation](#statistical-interpretation-of-cv-class-minimum)

- [Limitations](#limitations-and-dataset-dependent-decisions)

- [References](#references)

- [Change Log](#change-log)

> **Document status:** This document defines the project's integrated validation, spatial splitting,

> preprocessing, sampling, model-selection, and final evaluation protocol. It is intended to be

> version-controlled as a project-level methodology document.

---

## 1. Purpose

This protocol defines the integrated validation, spatial splitting, preprocessing, sampling, model-selection, and final evaluation procedure for the Tehran land-cover classification project.

The protocol is designed to prevent spatial leakage, maintain reproducibility, and ensure that the independent spatial test set remains untouched until the final evaluation.

---

## 2. Dataset and Feature Scope

### 2.1 Primary model feature stack

The final model uses exactly **31 predictor features**, organized in 9 groups:

#### Group 1 — Base Spectral Bands (6 features)

1. B2 (Blue)

2. B3 (Green)

3. B4 (Red)

4. B8 (NIR)

5. B11 (SWIR1)

6. B12 (SWIR2)

#### Group 2 — Base Spectral Indices (3 features)

7. NDVI

8. NDWI

9. NDBI

#### Group 3 — Water Mask (1 feature)

10. Water_Mask = `(NDWI > 0) AND (B11 < 2500) AND (B2 < 1800)`

#### Group 4 — Specialized Bare/Urban Indices (5 features)

11. BAEI = `(B4 + 0.3) / (B3 + B11)`

12. DBSI = `((B11 - B3) / (B11 + B3)) - NDVI`

13. BSI = `((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))`

14. MNDBaI = `(B4 - B2) / (B4 + B2)`

15. NDBI_NDVI_ratio = `NDBI / (NDVI + 1)`

#### Group 5 — Topographic (1 feature)

16. DEM_elevation (from Copernicus DEM GLO-30, resampled to 10m)

#### Group 6 — Red Edge Bands (4 features)

17. B5 (Red Edge 1, 705 nm)

18. B6 (Red Edge 2, 740 nm)

19. B7 (Red Edge 3, 783 nm)

20. B8A (Narrow NIR, 865 nm)

#### Group 7 — Advanced Vegetation Indices (4 features)

21. EVI = `2.5 * (B8 - B4) / (B8 + 6*B4 - 7.5*B2 + 1)`

22. MSAVI = `(2*B8 + 1 - sqrt((2*B8 + 1)^2 - 8*(B8 - B4))) / 2`

23. NDRE = `(B8 - B5) / (B8 + B5)`

24. GNDVI = `(B8 - B3) / (B8 + B3)`

#### Group 8 — Water/Urban Indices (4 features)

25. MNDWI = `(B3 - B11) / (B3 + B11)`

26. AWEI = `4*(B3 - B11) - (0.25*B8 + 2.75*B12)`

27. IBI = `(NDBI - (SAVI + MNDWI)/2) / (NDBI + (SAVI + MNDWI)/2)`

28. UI_urban = `(B11 - B8) / (B11 + B8)`

#### Group 9 — Texture Features (3 features)

29. NDVI_std = Local standard deviation of NDVI in 5×5 window

30. B11_std = Local standard deviation of B11 in 5×5 window

31. B8A_std = Local standard deviation of B8A in 5×5 window

**WorldCover is not a model predictor.**

**Rationale for 31 features:** Pilot experiments (documented in `T08_Pilot_Feature_Engineering.md`) showed that Texture features (Group 9) were critical for separating `built_up` from `bare_land` (Fisher's Ratio improved from 0.24 → 0.65). Red Edge bands and advanced indices further improved vegetation classification.

### 2.2 Auxiliary/reference data

**ESA WorldCover 2021 v200** is used as reference-label support and for reference-data construction. It is **not included** in the model feature stack.

**Copernicus DEM GLO-30** is used to derive:

- **DEM_elevation** — this is now part of the **primary 31-feature stack** (Group 5)

- **Slope and Topographic Texture** — these remain **Candidate Predictors** for possible inclusion in T10 (Ablation Study)

**Note:** With the update to v1.2, DEM elevation is no longer merely auxiliary; it is a confirmed predictor based on Pilot experiments. Slope and Topographic Texture remain candidates only.

---

## 3. Overall Train / Validation / Test Strategy

The evaluation structure is spatially independent and follows this order:

1. Construct and quality-control reference data.

2. Prepare the deterministic **31-feature** model feature stack.

3. Construct spatial blocks.

4. Separate and lock the independent spatial test set.

5. Use the remaining Development Pool for nested spatial cross-validation.

6. Perform sampling, weighting, and model-fitting operations only within the relevant training folds.

7. Fit the final selected model on the complete Development Pool.

8. Evaluate the final model once on the locked Independent Spatial Test.

Random, non-spatial cross-validation is not used for the main evaluation.

---

## 4. Independent Spatial Test

The Independent Spatial Test is constructed from **complete spatial blocks** and is kept fully separate from model development.

### Target geometry and deterministic block selection

- Target test area: approximately **20% of the study area**, subject to the spatial-block geometry.

- Test unit: complete spatial blocks.

- Only complete spatial blocks are eligible for Test selection.

- A candidate Test configuration is valid only if it satisfies the target-area criterion, the required class-representation check, the required spatial-coverage check, and the Test–Development separation rule defined below.

- When multiple valid block configurations are available, selection is deterministic:

  1. Prefer the configuration with the smallest absolute difference between Test area and the 20% target.

  2. If tied, prefer the configuration with the better spatial-coverage criterion according to the predefined coverage diagnostic.

  3. If still tied, select the configuration whose sorted `spatial_block_id` list is lexicographically smallest.

- No random selection is used for Independent Test block assignment.

- The final sorted Test `spatial_block_id` list must be recorded in the experiment/protocol output.

- Once locked, the Independent Test must not be used for preprocessing fitting, feature selection, hyperparameter tuning, threshold selection, model selection, or any other model-development decision.

The independent test is evaluated only once at the end.

### Minimum Class Representation in Independent Test

Every candidate Independent Test configuration must satisfy:

- **Every required land-cover class (Water, Vegetation, Built-up, Bare Land) must have at least 1 sample** in the Test set.

This is a **minimum feasibility condition**, analogous to the CV fold rule (Section 8). It ensures that the final Test evaluation can report per-class metrics.

If a candidate Test configuration fails this condition, it is **invalid** and must be rejected, regardless of its area or coverage score.

In addition, the final Test configuration's class distribution and sample counts must be recorded in `test_statistics.md` for transparency.

### Spatial Coverage Diagnostic

For each valid candidate Test configuration, spatial coverage is measured from the centroids of its selected spatial blocks.

- Compute the **mean pairwise Euclidean distance** between the centroids of all selected Test blocks.

- Normalize this value by the diagonal length of the study-area bounding box:

  `SpatialCoverageScore = mean_pairwise_centroid_distance / study_area_bbox_diagonal`

- A **higher SpatialCoverageScore** indicates that the selected Test blocks are more spatially dispersed across the study area and therefore provide broader geographic coverage.

- The diagnostic is used only as the **second-level tie-breaker** after the absolute difference from the 20% target area. It does not override the required class-representation, spatial-independence, or Test–Development separation constraints.

- If two valid configurations have the same coverage score within the implementation's documented numerical tolerance, proceed to the final lexicographic `spatial_block_id` tie-breaker.

**Important:**  

Two configurations are considered to have "nearly identical area" when:

|TestArea − 0.20 × StudyArea| ≤ 0.01 × StudyArea

(i.e., within ±1 percentage point of the 20% target area).

It does **not** guarantee that the Test set is spatially representative of the entire study area; it only provides a heuristic for preferring more spatially dispersed configurations among near-equal candidates.

The final judgement of representativeness should be based on the spatial distribution of Test blocks, class coverage, and comparison with the study-area characteristics, documented separately.

The coverage score and the selected block centroids must be recorded for the final Test configuration to ensure reproducibility.

---

## 5. Spatial Dependency and Leakage

Spatially adjacent pixels are not treated as independent observations.

To prevent spatial leakage:

- Spatial blocks are the grouping unit for cross-validation.

- A spatial block must not occur in both a training and validation fold.

- Sampling and weighting decisions for model training are performed only within the applicable Training Fold.

- Any fitted preprocessing operation must be fitted using Training Fold data only.

- The Independent Spatial Test remains completely isolated until final evaluation.

Reference-data construction is distinct from model-training sampling. Reference polygons and labels may be constructed before the split using the approved reference sources and quality-control rules, but no model-fitting decision may use information from the Independent Test.

---

## 6. Spatial Block Design (Operational Variogram-based Rule)

Spatial blocks are constructed before spatial cross-validation. Block size is selected using a deterministic, reproducible variogram-based procedure that is independent of model fitting.

### Step 1 — Define candidate block sizes

Candidate sizes: **[500 m, 1 km, 2 km, 3 km, 5 km]**  

These are chosen to cover a reasonable range of spatial scales for urban land-cover mapping in Tehran.

### Step 2 — Spatial dependence diagnostic variable

Use **NDVI** as the diagnostic variable.

- NDVI is calculated from Sentinel-2 bands **before any split**.

- It is deterministic, independent of model training, and represents a primary spectral dimension related to vegetation and urban surfaces.

- **No PCA or other data-dependent transformation** is used for this diagnostic to prevent any form of data leakage.

### Step 3 — Variogram calculation

1. Extract valid NDVI pixels across the entire study area.

   - If full-pixel variogram computation is computationally infeasible, a **deterministic spatially distributed subsample** may be used.

   - The maximum number of pixels and the sampling method must be recorded in `experiment_config.md` **before execution**.

   - The subsample must be **spatially distributed** (e.g., stratified grid sampling) to preserve spatial structure. Random subsampling without spatial distribution is **not permitted** because it biases the variogram estimate.

2. Compute the **experimental variogram** using `scikit-gstat` or an equivalent library.

3. Fit a **Spherical variogram model** to estimate the range.

   - The Spherical model is fixed by this protocol; **no automatic model selection** between Spherical/Exponential is permitted.

   - Rationale: The Spherical model is fixed by this protocol to ensure deterministic and reproducible block-size selection. It has a well-defined sill and range, which makes the estimation of the spatial-dependence range directly interpretable for block-size selection.

### Step 4 — Selection rule

For each candidate block size, compare it with the estimated variogram range. Select the **smallest block size** that satisfies **all three** conditions:

| Condition | Description |
|-----------|-------------|
| **A** | `block_size >= variogram_range` (ensures blocks are larger than the spatial dependence scale). |
| **B** | Produces a valid spatial CV structure: 5 usable folds, each with at least 1 sample per class in both training and validation portions. |
| **C** | Produces a valid Independent Test configuration: approximately 20% area, with at least 1 sample from each class in the Test set, and Test blocks not adjacent to Development blocks. |

**Important — Scope of the `block_size >= variogram_range` rule:**

Meeting this condition **reduces** spatial dependence between CV groups but does **not mathematically guarantee zero spatial autocorrelation** between adjacent blocks or adjacent folds. Spatial blocks are a practical grouping mechanism, not a proof of independence.

A sensitivity analysis across the candidate block sizes will be reported in the paper to document how results vary with block size. The selected block size is the operational choice that balances spatial-dependence reduction with valid fold geometry, not a claim of complete independence.

### Step 5 — Documentation

The following must be recorded in `experiment_config.md` **before** model training:

- Estimated variogram range (metres).

- Fitted Spherical variogram parameters.

- Whether full-pixel or subsampled variogram computation was used, and if subsampled, the maximum pixel count and sampling method.

- Selected block size.

- Number of spatial blocks.

- Final Independent Test block IDs.

- Spatial CV fold assignments.

**Rationale:**  

This procedure is fully operational, reproducible, and independent of model fitting. It ensures that blocks are large enough to reduce spatial dependence while maintaining a usable fold structure.

### Independent Test–Development spatial separation

Complete spatial blocks alone do not automatically guarantee independence across the Test–Development boundary. Therefore, after the Independent Test blocks are selected, **all spatial blocks directly adjacent to any selected Independent Test block are excluded from the Development Pool and designated as a spatial buffer/exclusion zone**.

This rule is deterministic and uses the selected spatial-block topology rather than an arbitrary distance threshold:

- Test blocks = locked Independent Test.

- Directly adjacent blocks = excluded buffer; not used for model development or final testing.

- All remaining eligible blocks = Development Pool.

- Test blocks and their buffer blocks must never appear in any Development Pool training/validation fold.

The adjacency definition must be implemented consistently from the spatial-block geometry (shared boundary or documented grid-neighbor relation).

Spatial blocks must never be split between folds.

---

## 7. Final Cross-Validation Strategy

The final development-stage validation method is:

**Nested StratifiedGroupKFold**

### Outer CV

- Baseline: **5 folds**

- Purpose: unbiased model-development evaluation and model-selection assessment.

- Group variable: `spatial_block_id`

- Target: `land-cover class`

- Unit: individual sample/pixel record, with spatial-block grouping enforced.

### Inner CV

- Baseline: **5 folds**

- Used for hyperparameter tuning and other model-selection operations inside each outer Training Fold.

- The same spatial grouping principle applies.

Random K-Fold or ordinary StratifiedKFold without spatial grouping is not used for the primary evaluation.

### Optional Baseline Comparison: Random CV

Random K-Fold CV (without spatial grouping) is **not part of the primary evaluation protocol** and must **never** be used for:

- Model selection

- Hyperparameter tuning

- Final performance reporting

However, if the project explicitly wishes to document the magnitude of spatial-leakage-induced optimism in performance estimates, a **secondary comparison** may be performed:

- Random K-Fold CV is run **only as a diagnostic baseline**.

- Its results are reported **separately** and clearly labeled as "non-spatial, leakage-prone baseline".

- The Random CV result must **never** replace or override the Spatial CV or Independent Test results.

- The comparison is reported as a methodological observation (e.g., "Macro F1 under Random CV = X vs. under Spatial CV = Y, showing the effect of spatial leakage"), not as a model-selection criterion.

- **The Random CV baseline must use the same 31-feature model stack and the same candidate models as the primary protocol.**

- **The Random CV baseline must use the same data pool (Development Pool) and the same random seed (`RANDOM_SEED = 42`).**

- **The locked Independent Spatial Test must never be used to evaluate the Random CV baseline.**

This comparison is **optional** and, if performed, must be documented in `experiment_config.md` with the exact configuration used.

---

## 8. Number of Folds and Operational Acceptance Rules

The baseline configuration is:

- Outer CV: 5 folds

- Inner CV: 5 folds

### Minimum block requirement for nested 5×5 CV

For the baseline 5×5 nested CV, the Development Pool must contain at least 7 independent spatial blocks so that every outer training partition can retain at least 5 independent spatial groups for the inner 5-fold StratifiedGroupKFold.

Structural reasoning:

- At least 5 blocks are needed for the outer CV (one per validation fold).

- With `n_groups = 6` and `n_splits = 5`, the pigeonhole principle guarantees at least one outer fold will hold 2 validation blocks, leaving only 4 blocks in the corresponding outer training partition.

- Inner 5-fold CV on 4 groups is not executable.

- Therefore, **7 is the structural minimum** for 5×5 nested CV: at worst, one outer fold holds 2 validation blocks, and every outer training partition retains at least 5 groups for the inner CV.

This is a structural feasibility minimum only; actual outer and inner fold assignments must additionally satisfy all class-coverage requirements.

If this condition cannot be satisfied, the protocol mandates reducing fold counts according to the 5×5 → 4×4 → 3×3 rule. Weakening the group constraint is never permitted.

**Robustness note:**  

Seven independent spatial blocks are the structural minimum for 5×5 nested CV (as justified above). Even at this minimum, the configuration is fragile: the outer fold holding 2 validation blocks leaves exactly 5 groups for the inner CV, meeting the inner fold requirement but with no margin. Where the actual data distribution permits, a larger number of independent spatial blocks (e.g., 10–15) is strongly preferred for more stable spatial performance estimates and greater robustness to class-coverage constraints. The actual number of usable blocks is determined by the data and the variogram-based block size, and must be reported in `experiment_config.md`.

### Class and sample coverage rule

The class-coverage rule applies **independently to both Outer and Inner CV splits**. For every Outer or Inner validation fold, every required land-cover class must have at least 1 validation sample, and the corresponding training portion must also contain at least 1 sample from every required class. A configuration that produces a valid Outer fold structure but fails Inner class coverage is operationally invalid.

This is a minimum feasibility rule, not a claim that one sample per class is statistically sufficient for stable performance estimation; class-wise sample counts must still be reported for every fold.

### Fold reduction rules

If the 5-fold configuration is not operationally valid:

1. Revise the spatial-block configuration if appropriate.

2. If the block structure itself is valid but the number of folds remains infeasible, reduce `n_splits` in this order:

   **5×5 → 4×4 → 3×3**

   The same value is applied consistently to both Outer and Inner CV unless a documented methodological reason requires otherwise. After each reduction step, the same class-coverage and spatial-block checks must be rerun.

3. Never split spatial blocks merely to increase the number of folds.

A fold is considered unusable if it fails the predefined spatial-block, sample-coverage, or class-coverage requirements.

---

## 9. Class Coverage and Invalid Fold Handling

Each candidate fold must be checked for the following. These checks apply **independently to both Outer and Inner CV splits**:

- Presence of every required land-cover class in the validation fold (**minimum: 1 sample per required class**).

- Presence of every required land-cover class in the training portion (**minimum: 1 sample per required class**).

- Independent spatial-block membership.

- Reported validation and training sample counts by class.

A fold/configuration that fails any of these minimum feasibility conditions is invalid.

If a fold configuration is invalid, the first response is to revise the spatial-block configuration. If necessary, reduce the number of folds according to:

**5×5 → 4×4 → 3×3**

After each change in `n_splits` (applied consistently to Outer and Inner CV as 5×5 → 4×4 → 3×3), the same class-coverage and spatial-block checks must be rerun. Spatial blocks must remain intact throughout this process.

---

## 10. Integrated Preprocessing Roadmap

### Processing order

The preprocessing workflow is divided into deterministic pre-split operations and fold-dependent operations.

#### Pre-split operations

These include:

- Reference-data construction and quality control.

- Sentinel-2 feature preparation.

- Deterministic calculation of the **31 model features**:

  - Base bands + indices (Groups 1-2)

  - Water_Mask (Group 3)

  - Specialized indices: BAEI, DBSI, BSI, MNDBaI, NDBI_NDVI_ratio (Group 4)

  - DEM_elevation (Group 5)

  - Red Edge bands: B5, B6, B7, B8A (Group 6)

  - Advanced indices: EVI, MSAVI, NDRE, GNDVI (Group 7)

  - Water/Urban indices: MNDWI, AWEI, IBI, UI_urban (Group 8)

  - Texture features: NDVI_std, B11_std, B8A_std (Group 9)

- Spatial-block construction.

#### Fold-wise operations

Any operation that learns parameters from the data must be performed inside the relevant Training Fold, including:

- Training sampling.

- Training weighting.

- Scaling.

- Imputation, if required.

- Feature selection, if used.

- Other fitted transformations.

No fitted preprocessing parameter may be estimated from the validation fold or Independent Test.

---

## 11. Reference Data Construction

Reference Data Construction occurs **before the Train/Development/Test split**.

It includes:

- Reference polygon generation and control.

- Use of **ESA WorldCover 2021 v200** as reference-label support.

- Use of Elevation as auxiliary data where explicitly defined.

- Label consistency checks.

- Geometry checks.

- Duplicate/overlap quality control.

- Invalid reference-record removal.

This stage constructs the reference dataset and does not constitute model-training sampling.

The Independent Test must not be used to tune or fit any model-development procedure.

---

## 12. Reference Polygon and Sampling Strategy

Reference polygons are the source of labeled observations.

### 12.1 Model-training sampling

**Model Training Sampling occurs only after the spatial split and only inside the current Training Fold.**

The purpose of this distinction is to prevent the sampling stage from creating overlap between training and validation/test data.

The protocol therefore explicitly separates:

- **Reference Data Construction:** pre-split.

- **Model Training Sampling:** post-split and Training-Fold-only.

---

## 13. Polygon Sample Cap

To prevent very large polygons from dominating the training data:

**`POLYGON_SAMPLE_CAP = 500` pixels per polygon**

The cap is applied deterministically within the relevant Training Fold.

When a polygon contains more than 500 valid pixels after all applicable quality-control and spatial-separation exclusions, exactly 500 pixels are selected using a reproducible random sample **with `RANDOM_SEED = 42`**. When a polygon contains 500 or fewer valid pixels, all valid pixels are retained. The implementation must record the polygon identifier, number of valid eligible pixels before capping, number retained, sampling method, and seed.

Pixels already excluded by quality-control or spatial-separation rules cannot be reintroduced through sampling.

---

## 14. Class Imbalance

Class imbalance is handled only within the training portion of the relevant fold.

Approved mechanisms include:

- **Training-fold class weighting** (preferred for this project).

- **Training-fold sampling** (if class weighting is insufficient).

Validation and Independent Test observations are **not** rebalanced for evaluation.

The selected approach must be recorded for every experiment.

**Project-specific decision:** Given the severe imbalance (`water` = 0.28% of dataset), **class weighting** will be the primary mechanism. The `class_weight="balanced"` setting in scikit-learn will be used for Random Forest and SVM; `scale_pos_weight` for XGBoost.

---

## 15. Fold-wise Preprocessing

Any learned preprocessing operation must be fitted using Training Fold data only.

The order is:

1. Identify the Training Fold.

2. Perform Training-Fold sampling.

3. Apply Training-Fold weighting where applicable.

4. Fit preprocessing transformations on the Training Fold.

5. Transform the corresponding validation fold using the parameters learned from the Training Fold.

6. Never fit preprocessing parameters on validation or Independent Test observations.

The same principle applies to imputation, scaling, feature selection, and other data-dependent transformations.

---

## 16. Hyperparameter Tuning

Hyperparameter tuning is performed inside the **inner spatial CV** of each outer Training Fold.

The Independent Test is never used to select hyperparameters.

Any preprocessing required for a candidate model must remain inside the corresponding inner Training Fold.

The complete tuning configuration, search space, scoring metric, and random seed must be recorded.

---

## 17. Models and Model Selection

Candidate models are evaluated under the same spatial validation protocol.

The primary model-selection metric is:

**Macro F1**

Secondary metrics include:

- Accuracy

- Macro Precision

- Macro Recall

- Per-class precision/recall/F1

A confusion matrix is retained as a diagnostic output.

Model selection decisions must be made using development-stage data only. The Independent Test must not influence model selection.

### Feature Stack Revision via Ablation

The baseline Feature Stack (31 features) is fixed for all baseline experiments. Any extension to the Feature Stack — including the possible addition of Slope or Topographic Texture from DEM — is evaluated **only through the approved Ablation Study (T10)**, under the same spatial validation protocol defined in this document.

If the Ablation Study demonstrates that adding Slope or Topographic Texture improves the primary metric (Macro F1) under the spatial validation protocol, the Feature Stack may be revised in a future version of this protocol (T03-v3). Until such a revision is formally approved and documented, the baseline 31-feature stack remains the only valid Feature Stack for model development.

---

## 18. Final Model and Independent Test

After model selection is complete:

1. The final model configuration is fixed.

2. The selected model is fitted on the complete Development Pool.

3. Any final fitted preprocessing is trained on the Development Pool only.

4. The locked Independent Spatial Test is transformed using the finalized development-fitted preprocessing.

5. The final model is evaluated on the Independent Test exactly once.

The Independent Test result provides the final held-out estimate of spatial generalization performance under this protocol.

---

## 19. End-to-End Workflow

```text

RAW DATA

   |

   v

Reference Data Construction (PRE-SPLIT)

   |

   +--> ESA WorldCover 2021 v200

   +--> Elevation (auxiliary only)

   +--> Reference polygon generation/control

   +--> Label / geometry / duplicate QC

   |

   v

Feature Preparation (PRE-SPLIT, deterministic)

   |

   +--> Sentinel-2 features

   +--> 31-feature final model stack

   |      Groups 1-9 (see Section 2.1)

   +--> WorldCover **NOT** a model predictor

   +--> Slope, Topographic Texture **NOT** in baseline

   |

   v

Spatial Block Construction (Variogram-based, Spherical model)

   |

   v

Independent Spatial Test Separation

   |

   +-------------------------------+

   |                               |

   v                               v

Development Pool            Independent Test

   |                               |

   |                         LOCKED / UNUSED

   v                               |

Nested Spatial CV                    |

   |                               |

   v                               |

Training Fold only                  |

   +--> Model Training Sampling     |

   +--> Weighting                   |

   +--> Fold-fitted preprocessing   |

   +--> Inner CV / tuning           |

   |                               |

   v                               |

Model Selection                     |

   |                               |

   v                               |

Final Model Fit on Development Pool |

   |                               |

   +---------------+---------------+

                   |

                   v

       Final Independent Test

          (once, at end)

0. Experiment Reproducibility Requirements

Every experiment must record:

Protocol version.

Feature-stack version (v2.0 — 31 features).

Reference-data version.

Spatial-block configuration and block size.

Variogram parameters (range, model type, subsampling details if applicable).

Independent-test block IDs.

Outer and inner CV fold configuration.

Sampling method.

Polygon sample cap.

Weighting method.

Preprocessing operations.

Model type.

Hyperparameter search space.

Selected hyperparameters.

Evaluation metrics.

Software/environment information.

RANDOM_SEED = 42

Random seed

The protocol explicitly fixes:

RANDOM_SEED = 42

This seed must be used wherever stochastic operations are performed, unless a method explicitly requires a different controlled seed; any deviation must be documented.

21. Mandatory Pre-Run Validation Checklist

Before running model training, confirm:

Feature scope

□ Exactly 31 model predictor features are used.

□ Features are organized in 9 groups (see Section 2.1).

□ WorldCover is not included as a model predictor.

□ Slope and Topographic Texture are not in the baseline 31-feature stack.

Reference data

□ ESA WorldCover version is exactly 2021 v200.

□ Reference polygons have passed geometry and label QC.

□ Reference Data Construction is completed before the split.

Spatial evaluation

□ Spatial blocks are constructed.

□ Independent Test uses complete spatial blocks.

□ Independent Test targets approximately 20% area.

□ Independent Test class representation (≥1 per class) and Spatial Coverage Diagnostic are checked.

□ Independent Test block selection follows the deterministic area/coverage/ID tie-breaking rule.

□ Final Independent Test spatial_block_id list is recorded.

□ Independent Test is locked before model development.

□ Directly adjacent blocks are assigned to the spatial buffer/exclusion zone.

□ No Test or buffer block appears in the Development Pool.

□ No spatial block appears in both training and validation/test.

Cross-validation

□ Nested StratifiedGroupKFold is used.

□ groups = spatial_block_id.

□ y = land-cover class.

□ Unit = sample/pixel record.

□ Outer CV baseline = 5 folds.

□ Inner CV baseline = 5 folds.

□ Fold adequacy checks have passed.

□ If required, fold reduction follows 5×5 → 4×4 → 3×3 (applied consistently to both Outer and Inner CV).

□ Class-coverage rule is verified independently for every Inner CV split, not only for Outer folds.

Nested CV block requirement

□ Development Pool contains at least 7 independent spatial blocks (structural minimum for 5×5 nested CV).

□ Within every outer training partition, at least 5 independent spatial groups remain as input to the inner StratifiedGroupKFold.

□ The same class-coverage rule is verified independently for every Inner CV validation fold and its corresponding Inner training portion.

□ The total number of independent spatial blocks in the Development Pool is reported in experiment_config.md.

□ If not satisfied, fold reduction follows 5×5 → 4×4 → 3×3 (group constraint is never weakened).

Block Size Variogram gate

□ Variogram computed on NDVI (full pixels or documented spatially distributed subsample).

□ Subsample method and maximum pixel count recorded in experiment_config.md if used.

□ Spherical variogram model fitted (no automatic model selection).

□ Variogram range estimated.

□ Candidate block sizes (500m, 1km, 2km, 3km, 5km) evaluated.

□ Smallest block size satisfying block_size >= range and valid CV/Test geometry selected.

□ Sensitivity analysis plan for block size documented.

□ Selected block size, variogram parameters, and fold assignments recorded before execution.

Training-only operations

□ Model Training Sampling occurs only after the split.

□ Sampling occurs only within the current Training Fold.

□ Weighting occurs only within the current Training Fold.

□ Scaling/imputation/feature selection are fitted only on Training Fold data.

□ Hyperparameter tuning is performed inside inner CV.

Fold adequacy

□ Every required class has at least 1 validation sample in every validation fold.

□ Every required class has at least 1 training sample in every training portion.

□ Per-class training and validation sample counts are recorded for every fold.

Reproducibility

□ RANDOM_SEED = 42 is explicitly set.

□ All experiment settings are recorded.

□ Independent Test has not been used for model-development decisions.

22. Protocol Decision Summary

Topic	Final decision

Model Feature Stack	31 features

Model Features	B2, B3, B4, B8, B11, B12, NDVI, NDWI, NDBI, Water_Mask, BAEI, DBSI, BSI, MNDBaI, NDBI_NDVI_ratio, DEM_elevation, B5, B6, B7, B8A, EVI, MSAVI, NDRE, GNDVI, MNDWI, AWEI, IBI, UI_urban, NDVI_std, B11_std, B8A_std

DEM-derived features	DEM_elevation is confirmed. Slope and Topographic Texture are Candidates (only tested in T10).

Texture features	NDVI_std, B11_std, B8A_std (local std in 5×5 window)

WorldCover	ESA WorldCover 2021 v200

WorldCover role	Reference-label support; not a model feature

Independent Test	Spatially independent

Test target	About 20% area

Test unit	Complete Spatial Blocks

Test block selection	Deterministic: closest area to 20%, then spatial-coverage criterion, then lexicographically smallest sorted spatial_block_id list

Test class representation	Minimum 1 sample per class (feasibility condition)

Test IDs	Final sorted spatial_block_id list recorded

Test–Development separation	Directly adjacent blocks excluded as spatial buffer

Random CV	Not used for main evaluation

CV strategy	Nested StratifiedGroupKFold

Outer CV	5-Fold baseline

Inner CV	5-Fold baseline

Minimum Development blocks (nested 5×5)	At least 7 independent spatial blocks (structural minimum); each outer training partition must retain at least 5 independent spatial groups as input to the inner CV.

CV groups	spatial_block_id

CV target	land-cover class

Split unit	Sample/pixel record with spatial block grouping

Block leakage	Prohibited

Block Size selection	Operational Variogram-based rule (Section 6)

Variogram variable	NDVI (no PCA)

Variogram model	Spherical (fixed)

Candidate block sizes	500 m, 1 km, 2 km, 3 km, 5 km

Block Size selection rule	Smallest candidate where block_size >= variogram_range, producing valid CV folds and Independent Test.

Fold adequacy rule	Every required class ≥1 validation sample and ≥1 training sample per fold; independent spatial blocks required

Fold reduction	5×5 → 4×4 → 3×3, applied consistently to both Outer and Inner CV unless a documented methodological reason requires otherwise

Reference Data Construction	Pre-split

Model Training Sampling	Post-split, Training-Fold-only

Class imbalance handling	Training-fold class weighting (primary); sampling only if needed

Polygon sample cap	500 pixels/polygon; if >500 valid pixels, reproducible random selection with RANDOM_SEED = 42

Primary Metric	Macro F1

Secondary Metrics	Accuracy, Macro Precision, Macro Recall, per-class metrics

Diagnostic	Confusion Matrix

Random Seed	42

Final model	Fit on all Development Pool

Independent Test	Once at end

Class coverage	Every required class must have ≥1 sample in every Outer and Inner validation fold AND in its corresponding training portion.

Random CV (optional baseline)	Allowed only as a secondary diagnostic comparison; never used for model selection, tuning, or final reporting.

Statistical interpretation of CV class minimum

The minimum requirement of 1 sample per required class per fold is a feasibility condition only. It guarantees technical class presence but does not guarantee a statistically stable estimate of class-wise performance or Macro F1.

If an approved project-level statistical sample threshold is defined elsewhere, that threshold should be applied in addition to this feasibility rule. No arbitrary higher threshold is introduced in this protocol in the absence of an approved project-level value.

23. Limitations and Dataset-Dependent Decisions

The protocol establishes the evaluation logic and leakage controls, while some numerical decisions remain dataset-dependent.

In particular:

Spatial block size is determined by the variogram range estimated from the actual NDVI data, which may vary across the study area.

The final number of usable CV folds depends on the number and distribution of independent spatial blocks and class coverage.

The exact independent-test block configuration must satisfy both the approximate 20% area target and spatial/class coverage requirements.

Any deviation from the protocol must be documented and approved before final model evaluation.

These dataset-dependent decisions must not be resolved by using information from the locked Independent Test.

24. References

The protocol integrates the project's approved preprocessing roadmap and validation methodology, including the defined feature stack, reference-data procedure, spatial-block strategy, nested spatial cross-validation, fold-wise preprocessing, sampling rules, and independent spatial test design.

Key related documents:

T02 v1.1 — Data \& Resource Acquisition

T06_Feature_Stack.md — Feature Stack Construction

T07_Sample_Extraction.md — Sample Extraction

T08_EDA.md — EDA \& Feature Analysis

T08_Pilot_Feature_Engineering.md — Pilot Experiments

Change Log

Correction 1 — Feature count

Replaced all references to a 10-feature final stack with the correct 9-feature model stack.

Correction 2 — WorldCover version

Standardized all references to ESA WorldCover 2021 v200.

Correction 3 — Elevation

Clarified that Elevation is Auxiliary Data and not part of the predictive Feature Stack.

Correction 4 — Workflow wording

Explicitly separated Reference Data Construction (pre-split) from Model Training Sampling.

Correction 5 — Random seed

Added explicit protocol-level setting: RANDOM_SEED = 42.

Correction 6 — Operational Block Size rule

Replaced the abstract "predefined spatial-dependence diagnostic" with a concrete, operational Variogram-based rule.

Correction 7 — Operational Fold Adequacy rule

Replaced ambiguous wording with explicit minimum feasibility.

Correction 8 — Deterministic Independent Test selection

Added deterministic Test-block selection rule.

Correction 9 — Test–Development spatial separation

Added operational spatial buffer rule.

Correction 10 — Operational Spatial Coverage Diagnostic

Defined the Spatial Coverage Diagnostic.

Correction 11 — Test Class Representation

Added explicit minimum feasibility condition for the Independent Test.

Correction 12 — Polygon Sample Cap implementation

Specified that polygons with >500 valid pixels retain exactly 500 pixels.

Correction 13 — Version alignment

Unified the document version to v1.

Correction 14 — Variogram model fixed to Spherical

The variogram model is now fixed to Spherical.

Correction 15 — Block Size rule scope clarified

Added explicit clarification that block_size >= variogram_range reduces but does not guarantee elimination of spatial autocorrelation.

Correction 16 — Nested CV block requirement corrected

Added explicit requirement that for 5×5 nested CV, the Development Pool must contain at least 6 blocks (later corrected to 7).

Correction 17 — Removed outdated Block Size wording from Decision Summary

Correction 18 — Variogram computation subsampling rule

Correction 19 — Nested CV wording clarified

Correction 20 — Robustness note for minimum block count

Correction 21 — Variogram rationale softened

Correction 22 — Fold reduction applied consistently to Outer and Inner CV

Correction 23 — Minimum Development blocks corrected to 7

Correction 24 — Class coverage rule explicitly extended to Inner CV

Correction 25 — "Within 1% of 20%" made operational

Correction 26 — Random CV as optional secondary baseline

Correction 27 — DEM-derived features status clarified as Candidate Predictors

Correction 28 — Feature Stack expanded from 9 to 31 features

Following the EDA findings in T08 and the Pilot experiments documented in T08_Pilot_Feature_Engineering.md, the Feature Stack was expanded from 9 to 31 features. Rationale:

Texture features (local standard deviation) improved bare_land F1 from 0.29 to 0.43 (+50%)

Red Edge bands and advanced indices improved vegetation F1 from 0.77 to 0.81

Specialized indices and DEM improved built_up F1 from 0.91 to 0.95

Summary of improvement:

Metric	9 features	31 features	Δ

Macro F1	0.7180	0.7942	+0.0762

bare_land F1	0.2500	0.4339	+0.1839

This change supersedes all earlier references to a 9-feature stack. The Feature Stack is now fixed at 31 features for the baseline model.

Correction 29 — DEM_elevation promoted to confirmed predictor

Based on Pilot results, DEM_elevation is now a confirmed predictor in the 31-feature stack (Group 5). Slope and Topographic Texture remain Candidate Predictors for T10.

Correction 30 — Class imbalance handling specified

Given water = 0.28% of dataset, class weighting is now the primary approved mechanism (Section 14). class_weight="balanced" for RF and SVM; scale_pos_weight for XGBoost.
