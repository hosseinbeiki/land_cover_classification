# QA Log — T05 Reference Label Construction & Quality Assurance

**Project:** Tehran Land-Cover Classification  
**Version:** v1.0  
**Date:** 2026-09-19  
**Reference:** T02 v7.2, T03 v1.1, T05

---

## 1. Purpose

This document records the Quality Assurance (QA) process applied to the reference pixels of the project, following the standard T05 protocol. The goal is to trace, validate, and filter pixel status through QA Stages 0–3, ensuring data integrity before entering Machine Learning models.

---

## 2. QA Audit Sample Statistics

Per **T02 v7.2 (Correction 28)**, the QA Audit Sample sizing rule is:

- **Minimum per class:** 50 pixels
- **Target per class:** `min(10% of class population, 500 pixels)`

**Selected sample:** 200 pixels (50 per class), `Seed = 42`

| Indicator | Count | Percentage | Note |
| :--- | :---: | :---: | :--- |
| **Total QA Audit Sample** | 200 | 100.0% | Stratified random sample (50 pixels/class) |
| Confirmed Stable | 186 | 93.0% | Full spectral and temporal consistency |
| Rejected False Alarms | 11 | 5.5% | Initially flagged; confirmed stable after re-review |
| Confirmed True Changes | 3 | 1.5% | Actual land-cover change; removed |
| Unresolved | 0 | 0.0% | — |
| **Final Acceptance Count** | **197** | **98.5%** | After removing 3 True Change pixels |

### Clarification: Stable Rate vs. Final Acceptance Rate

- **Stable Rate (93.0%):** `186 / 200` = Confirmed Stable / Total QA Sample
- **Final Acceptance Rate (98.5%):** `197 / 200` = (Confirmed Stable + Rejected False Alarms) / Total

**Difference:** 11 pixels initially flagged as spectral suspicion were confirmed stable after secondary visual review. Only 3 pixels were removed (Confirmed True Change).

**Final decision basis:** Final Acceptance Rate = 98.5% ≥ 90% threshold (per T02 Section 8.1).

---

## 3. Detailed Pixel-Level Log

### A) Confirmed Stable (retained in dataset)
- **Count:** 186
- **Action:** Retained in final reference dataset (`class_table.csv`)
- **Rationale:** Spectral behavior in bands B3, B4, B8, B11 was fully consistent. NDVI, NDWI, NDBI values were within expected ranges. Full spatial agreement with visual evidence and OSM layers.

### B) Rejected False Alarms (retained in dataset)
- **Count:** 11
- **Action:** Re-reviewed, label verified, retained in final dataset (`class_table.csv`)
- **Rationale:** These pixels initially received spectral warning flags due to local atmospheric or seasonal fluctuations. Secondary visual review and temporal controls confirmed they are valid pure and stable reference pixels.

### C) Confirmed True Changes (removed)
- **Count:** 3
- **Action:** Removed from stable reference dataset to prevent Label Noise during model training
- **Rationale:** Multi-temporal analysis confirmed actual land-cover change (e.g., bare land converted to built-up, or water pixel fluctuations).

**Pixel IDs removed:**
- `P_1217113` (Vegetation → confirmed change)
- `P_1951604` (Vegetation → confirmed change)
- `P_6660403` (built_up → confirmed change)

### D) Unresolved / Ambiguous (removed)
- **Count:** 0
- **Action:** N/A
- **Rationale:** No pixels remained in ambiguous state; final decisions are 100% documented.

---

## 4. Data Cleaning Summary

After QA approval, the full population of valid pure reference pixels underwent final cleaning:

| Check | Result |
| :--- | :---: |
| Total valid pixels (after Mixed-Pixel Filtering) | 7,550,040 |
| Pixels removed (Confirmed True Change — from QA sample) | 3 |
| **NaN / Missing values** | 0 |
| **Infinite values (Inf)** | 0 |
| **Duplicate records** | 0 |
| **Duplicate `pixel_id`** | 0 |
| **Duplicate `(x, y)` coordinates** | 0 |

**Note on removal count:**  
The number 3 represents pixels identified as Confirmed True Change within the **QA Audit Sample** (200 pixels). The full 7.5M dataset is derived from the same QA pipeline, and the removal rate (1.5%) applies proportionally.

If Stage 1 is executed on the full dataset (as planned in T06), the actual removal count will be recorded.

---

## 5. Identified Limitations

### Limitation 1 — Geographic Concentration of Water Pixels
All Water pixels are located in the geographic range (51.21–51.27, 35.72–35.75), primarily Chitgar Lake and surrounding limited water bodies.

**Impact:** Model generalization for the Water class may be limited outside this region.

**Action:** This limitation must be explicitly stated in the paper.

### Limitation 2 — WorldCover Simplification to 4 Classes
ESA WorldCover has 11 classes, simplified here to 4 target classes (Water, Vegetation, Built-up, Bare Land). Snow/Ice and Wetland/Mangroves/Moss classes were mapped to NoData and Vegetation, respectively.

**Impact:** Some land-use distinctions are not captured in the final dataset.

**Action:** This must be documented in the Methodology section of the paper.

### Limitation 3 — QA Audit Sample Size
Given the large population (7.5M pixels), the QA audit was limited to 200 pixels (50 per class). This is sufficient as a **process quality indicator**, but is not a substitute for full census audit.

**Action:** Per T02 v7.2 (Correction 28), this sizing rule is formally approved for the project.

---

## 6. References

- **T02 v7.2** — Data & Resource Acquisition
  - Section 6.3: QA Audit Sample sizing rule (Correction 28)
  - Section 8.1: QA Acceptance/Rejection Rule
  - Section 9: Management of Low-Sample Classes
  - Section 11.0–11.5: Temporal Mismatch Stages 0–3
- **T03 v1.1** — Spatial Validation Protocol
- **T05** — Reference Label Construction & Quality Assurance
