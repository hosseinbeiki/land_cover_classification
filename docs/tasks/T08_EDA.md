---
title: "T08 — Exploratory Data Analysis \& Feature Analysis"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Completed"
date: "2026-10-09"

---

# T08 — EDA \& Feature Analysis

**Project:** Tehran Land-Cover Classification  

**Version:** v1.0  

**Date:** 2026-10-09  

**Reference:** T02 v1.1, T03 v1.1, T05, T06, T07

---

## 1. Purpose

This document reports the Exploratory Data Analysis (EDA) of the final training dataset produced in T07. The analysis informs feature selection, model design, and validation strategy for T09 (Model Training).

**Input:** `data/processed/class_table_final.csv`  

**Shape:** 5,363,485 rows × 16 columns

---

## 2. Descriptive Statistics

Statistics computed over all 10 features (5,363,485 valid pixels):

| Feature | Min | Max | Mean | Std | Skew | Kurtosis |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | 529.00 | 24,432.00 | 2,459.87 | 721.99 | 1.80 | 11.88 |
| B3 | 415.00 | 22,064.00 | 2,867.56 | 787.09 | 1.59 | 9.26 |
| B4 | 657.00 | 20,289.00 | 3,165.45 | 884.23 | 1.21 | 6.34 |
| B8 | 1,180.00 | 18,752.00 | 3,736.28 | 764.23 | 1.25 | 8.95 |
| B11 | 1,422.00 | 16,117.69 | 4,153.92 | 744.09 | 0.80 | 5.39 |
| B12 | 1,374.56 | 16,377.19 | 3,883.18 | 845.74 | 0.93 | 5.44 |
| NDVI | -0.3129 | 0.6637 | 0.0898 | 0.0915 | 2.07 | 5.05 |
| NDWI | -0.7785 | 0.2687 | -0.1370 | 0.0826 | -1.58 | 3.47 |
| NDBI | -0.3854 | 0.6422 | 0.0548 | 0.0700 | -0.72 | 1.70 |
| **Water_Mask** | 0.00 | 1.00 | 0.0027 | 0.0516 | 19.28 | 369.86 |

**Observations:**

- Spectral bands show positive skew (tilted toward higher values)

- Indices are more balanced

- Water_Mask has extreme skew — expected for a rare binary feature (0.27% water)

---

## 3. Per-Class Statistics

### 3.1 Mean values per class

| Feature | water | vegetation | built_up | bare_land |
| :--- | ---: | ---: | ---: | ---: |
| B2 | 1,352 | 1,872 | 2,566 | 2,598 |
| B3 | 1,580 | 2,286 | 2,970 | 3,108 |
| B4 | 1,420 | 2,546 | 3,274 | 3,511 |
| B8 | 1,384 | 3,739 | 3,746 | 3,781 |
| B11 | 1,635 | 3,750 | 4,230 | 4,427 |
| B12 | 1,560 | 3,189 | 4,011 | 4,126 |
| NDVI | -0.013 | **0.196** | 0.073 | 0.038 |
| NDWI | **+0.065** | -0.243 | -0.120 | -0.098 |
| NDBI | 0.082 | 0.001 | 0.063 | 0.080 |

**Key observations:**

- **water** is clearly separated in B11 (1,635 vs 3,750+), B12, and NDWI

- **vegetation** stands out in NDVI (0.196 — highest)

- **built_up** and **bare_land** are very close in all features

---

## 4. Class Separability (Fisher's Ratio)

Fisher's Ratio = `(μ₁ - μ₂)² / (σ₁² + σ₂²)`. Higher = more separable.

### 4.1 Top 3 discriminative features per class pair

| Class Pair | Rank 1 | Rank 2 | Rank 3 |
| :--- | :--- | :--- | :--- |
| **water vs vegetation** | Water_Mask (18.83) | B8 (13.25) | B11 (9.29) |
| **water vs built_up** | Water_Mask (18.85) | B11 (10.14) | B8 (7.94) |
| **water vs bare_land** | B11 (20.43) | Water_Mask (18.83) | B12 (18.02) |
| **vegetation vs built_up** | NDWI (0.95) | B2 (0.67) | NDVI (0.63) |
| **vegetation vs bare_land** | NDWI (1.55) | B2 (1.39) | B3 (1.37) |
| **built_up vs bare_land** | NDVI (0.24) | NDWI (0.10) | B4 (0.05) |

### 4.2 Critical Finding

**Fisher's Ratio > 10:** Excellent separation (water vs all other classes)  

**Fisher's Ratio 1-5:** Moderate (vegetation vs bare_land)  

**Fisher's Ratio < 1:** Poor (vegetation vs built_up, built_up vs bare_land)

**Conclusion:** 

- ✅ Water is highly separable from all classes

- ⚠️ built_up vs bare_land is the **hardest classification problem** in this dataset

---

## 5. Correlation Analysis

Computed on a random sample of 100,000 pixels.

### 5.1 Highly correlated pairs (|r| > 0.95)

| Pair | Pearson r |
| :--- | ---: |
| B2 ↔ B3 | 0.9716 |
| B2 ↔ B4 | 0.9531 |
| B3 ↔ B4 | 0.9773 |
| B11 ↔ B12 | 0.9769 |

**Interpretation:**

- Visible bands (B2, B3, B4) are strongly correlated → expected

- SWIR bands (B11, B12) are strongly correlated → expected

- This is normal for multispectral data, not a data quality issue

**Impact:**

- Random Forest and XGBoost: **not affected** (handle multicollinearity well)

- SVM: potentially affected, but StandardScaler + regularization mitigates

- Full analysis saved in `T08_correlation.csv`

---

## 6. Feature Importance (Random Forest)

Quick RF model (100 trees, max_depth=15) on 200,000-sample subset.

| Rank | Feature | Importance | Cumulative |
| :---: | :--- | ---: | ---: |
| 1 | **B2** | 0.1779 | 17.8% |
| 2 | **B12** | 0.1725 | 35.0% |
| 3 | **NDWI** | 0.1687 | 51.9% |
| 4 | NDVI | 0.1174 | 63.7% |
| 5 | B11 | 0.0988 | 73.5% |
| 6 | B4 | 0.0866 | 82.2% |
| 7 | NDBI | 0.0699 | 89.2% |
| 8 | B8 | 0.0531 | 94.5% |
| 9 | B3 | 0.0502 | 99.5% |
| 10 | Water_Mask | 0.0049 | 100.0% |

### 6.1 Observations

- **Top 3 features** (B2, B12, NDWI) account for **~52%** of total importance

- **B2 (Blue)** is the top feature — highly informative for water and vegetation

- **Water_Mask** has very low importance (0.005)

  - Reason: RF can derive this information directly from B11, B2, NDWI

  - Water_Mask is **deterministic** from these three → redundant for tree models

  - For SVM, Water_Mask may still be useful (explicit binary signal)

---

## 7. Key Findings

### 7.1 Confirmed Strengths

| # | Finding | Impact |
| :---: | :--- | :--- |
| 1 | Water is highly separable from all classes | ✅ High water F1 expected |
| 2 | Top 3 features (B2, B12, NDWI) carry >50% information | ✅ Efficient feature set |
| 3 | No missing values, no duplicates | ✅ Clean dataset |
| 4 | Water_Mask correctly identifies 95% of water pixels | ✅ Reliable signal |

### 7.2 Identified Challenges

| # | Challenge | Severity | Mitigation |
| :---: | :--- | :---: | :--- |
| 1 | `built_up` vs `bare_land` poorly separable (Fisher < 0.25) | 🔴 | Class weighting + report as limitation |
| 2 | `vegetation` vs `built_up` moderately hard (Fisher ~1) | 🟡 | NDVI/NDWI help |
| 3 | Class imbalance: water = 0.28% | 🔴 | Class weighting in T09 |
| 4 | Multicollinearity in visible + SWIR bands | 🟢 | RF/XGB fine; SVM with regularization |

### 7.3 Feature Stack Recommendations

**For T09 (Baseline Model Training):**

- Use **all 10 features** (baseline)

- Apply **class weighting** for `water` class

- Metric: **Macro F1** (handles imbalance)

**For T10 (Ablation Study):**

Test the following feature sets:

| Experiment | Feature Set | Purpose |
| :--- | :--- | :--- |
| A | Bands only (6) | Baseline |
| B | Indices only (3) | Index contribution |
| C | Bands + Indices (9) | T06 baseline |
| D | Bands + Indices + Water_Mask (10) | Current baseline |
| E | Top-5 features (B2, B12, NDWI, NDVI, B11) | Feature selection test |
| F | Bands without B3 (5) + Indices + Water_Mask | Reduce multicollinearity |

---

## 8. Visualizations

| Figure | File | Purpose |
| :--- | :--- | :--- |
| Feature Importance | `figures/T08_feature_importance.png` | Bar chart of RF importances |
| Separability Heatmap | `figures/T08_separability_heatmap.png` | Fisher's Ratio per class pair × feature |

---

## 9. Files Created

| File | Type | Location |
| :--- | :--- | :--- |
| `T08_statistics.csv` | Table | `docs/tasks/` |
| `T08_per_class_statistics.csv` | Table | `docs/tasks/` |
| `T08_separability.csv` | Table | `docs/tasks/` |
| `T08_correlation.csv` | Table | `docs/tasks/` |
| `T08_feature_importance.csv` | Table | `docs/tasks/` |
| `T08_feature_importance.png` | Figure | `figures/` |
| `T08_separability_heatmap.png` | Figure | `figures/` |

---

## 10. Handover to T09

The EDA confirms that:

1. **All 10 features are valid** for training

2. **Water_Mask** should be kept (useful for SVM, redundant for RF)

3. **Class imbalance** must be addressed (water = 0.28%)

4. **built_up vs bare_land** is the hardest pair → will show lowest F1

**Ready for T09 — Baseline Model Training.**

---

## 11. References

- **T02 v1.1** — Data \& Resource Acquisition

- **T03 v1.1** — Spatial Validation Protocol

- **T05** — Reference Label Construction

- **T06** — Feature Stack Construction

- **T07** — Sample Extraction \& Dataset Construction

- **T08** — This document

---

## 12. Sign-off

| Role | Name | Status |
| :--- | :--- | :---: |
| Formal Analysis | سپهوند | ✅ |
| Investigation | علی قباخلو | ✅ |
| Validation | رضا خدادوست | ✅ |
| Project Lead | حسین | ✅ |
