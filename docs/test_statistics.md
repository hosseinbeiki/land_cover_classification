# Test Statistics — T05 Reference Dataset

**Project:** Tehran Land-Cover Classification  
**Version:** v1.0  
**Date:** 2026-09-19  
**Reference:** T02 v7.2, T03 v1.1, T05

---

## 1. Purpose

This document reports the analytical statistics, QA metrics, and statistical evaluation results for the project's reference dataset, following the T05 protocol. The goal is to provide quantitative documentation of data integrity, stability, and class distribution before the Machine Learning phase.

---

## 2. Class Distribution Statistics (Full Reference Dataset)

After initial filters and separation of pure reference pixels, the total number of valid records is **7,550,040 pixels**. The distribution across the four target classes is:

| Class Name | Class ID | Valid Pixels | Share (%) | T05 Threshold (≥100 pixels) |
| :--- | :---: | :---: | :---: | :---: |
| **water** | 1 | 21,236 | 0.28% | PASS |
| **vegetation** | 2 | 1,062,080 | 14.07% | PASS |
| **built_up** | 3 | 6,260,220 | 82.92% | PASS |
| **bare_land** | 4 | 206,504 | 2.74% | PASS |
| **Total** | — | **7,550,040** | **100.0%** | **PASS** |

**Status:** Stage 12 of T05 (Data Cleaning) — PASSED

### ⚠️ Critical Finding: Severe Class Imbalance

The dataset exhibits **severe class imbalance**:

- `built_up` dominates at **82.92%**
- `water` is extremely underrepresented at **0.28%**
- The ratio between largest and smallest class is **~295:1**

**Implications:**
1. A naive classifier predicting "built_up" for all pixels would achieve 82.92% accuracy — this is **misleading**.
2. **Macro F1** (the project's primary metric per T03 v1.1) is the correct metric choice and will not be fooled by this imbalance.
3. **Class weighting or sampling** will be required in T09 (Model Training), exclusively within Training Folds as defined in T03 v1.1 Section 14.
4. The Independent Spatial Test must preserve class representation (per T03 v1.1 Section 4) — this will be checked carefully.

---

## 3. QA Audit Sample Statistics

Per **T02 v7.2 (Correction 28)**, the QA Audit Sample sizing rule is:

- **Minimum per class:** 50 pixels
- **Target per class:** `min(10% of class population, 500 pixels)`

**Selected sample:** 200 pixels (50 per class), `Seed = 42`

| Indicator | Count |
| :--- | :---: |
| Total QA Audit Sample | 200 |
| Confirmed Stable | 186 |
| Rejected False Alarms | 11 |
| Confirmed True Changes | 3 |
| Unresolved | 0 |

### Key QA Performance Indicators

1. **Stable Rate:** `186 / 200` = **93.0%**
2. **Final Acceptance Rate:** `197 / 200` = **98.5%**
3. **T05 Acceptance Threshold:** ≥ 90% stability required
4. **QA Audit Result:** **ACCEPT**

### ⚠️ Note on QA Sample Representativeness

The QA Audit Sample was **stratified** (50 pixels per class), meaning it intentionally balanced the classes for quality assessment. This is **different from the full dataset distribution**, which is severely imbalanced (82.92% built_up).

The QA Sample is therefore a **process quality indicator**, not a representative sample of the class distribution.

---

## 4. Data Cleaning Metrics (Stage 13)

| Check | Method | Result |
| :--- | :--- | :---: |
| Missing values (NaN) | `df.isna().sum()` | 0 |
| Infinite values (Inf) | `np.isinf()` on NDVI, NDWI, NDBI | 0 |
| Fully duplicate records | `df.duplicated().sum()` | 0 |
| Duplicate `pixel_id` | `df["pixel_id"].duplicated().sum()` | 0 |
| Duplicate `(x, y)` coordinates | Groupby on x,y | 0 |

**Outcome:** All checks passed. The reference dataset is structurally clean.

---

## 5. Statistical Interpretation

The full reference dataset (7,550,040 pixels) is derived from a reproducible QA pipeline and is considered **ready for Machine Learning**, subject to the following documented limitations.

**Statistical caveat on QA Sample:**  
With n = 50 per class, the 95% confidence interval width on the Stable Rate is approximately ±10 percentage points. The observed 93.0% is therefore consistent with a true stability rate anywhere in the range ~83–100%. This is acceptable for a **process quality indicator**, not a precise population estimate.

**Statistical caveat on Class Imbalance:**  
The severe imbalance (82.92% / 14.07% / 2.74% / 0.28%) is a known characteristic of Tehran's urban land-cover composition as mapped by WorldCover 2021. It is not an artifact of the QA pipeline, but a **realistic reflection of the Study Area**. This must be explicitly addressed in model training (T09) and reported in the paper.

---

## 6. References

- **T02 v7.2** — Data & Resource Acquisition
  - Section 6.3: QA Audit Sample sizing rule (Correction 28)
  - Section 8.1: QA Acceptance/Rejection Rule
- **T03 v1.1** — Spatial Validation Protocol
  - Section 14: Class Imbalance handling
  - Section 4: Independent Spatial Test class representation
- **T05** — Reference Label Construction & Quality Assurance
- **`docs/QA_Log.md`** — Full QA decision log
- **`data/processed/class_table.csv`** — Final reference dataset (7,550,040 pixels)
