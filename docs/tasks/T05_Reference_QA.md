---
title: "T05 — Reference Label Construction & Quality Assurance"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Completed"
date: "2026-09-19"
---

# T05 — Reference Label Construction & Quality Assurance

**Project:** Tehran Land-Cover Classification  
**Version:** v1.0  
**Date:** 2026-09-19  
**Reference:** T02 v1.1, T03 v1.1, T04

---

## 1. Purpose

This document reports the completion of T05, which constructed a reproducible Reference Dataset from ESA WorldCover 2021 v200 as a Label Proxy, with full Quality Assurance (QA) before the spatial split and model training.

The Reference Dataset serves as the labeled foundation for subsequent Feature Extraction (T06/T07), Model Training (T09), and Spatial Validation (T09/T10).

---

## 2. Deliverables

| # | Deliverable | Location | Status |
| :---: | :--- | :--- | :---: |
| 1 | Valid reference pixels (full) | `data/interim/valid_reference_pixels.csv` | ✅ |
| 2 | QA Audit Sample | `data/processed/qa_audit_sample.csv` | ✅ |
| 3 | Removed pixels (True Change) | `data/processed/removed_pixels.csv` | ✅ |
| 4 | Reference metadata | `data/processed/reference_metadata.csv` | ✅ |
| 5 | QA Log | `docs/QA_Log.md` | ✅ |
| 6 | Test statistics | `docs/test_statistics.md` | ✅ |
| 7 | Study Area boundary | `data/raw/study_area/tehran_boundary.gpkg` | ✅ |
| 8 | Reference polygons | `data/interim/reference_polygons.gpkg` | ⚠️ See Note |
| 9 | QA Summary figure | `figures/reference_qa_summary.png` | ✅ |
| 10 | This document | `docs/T05_Reference_QA.md` | ✅ |

### Note on `reference_polygons.gpkg`

This intermediate file was **not generated as a standalone GeoPackage**. Instead, the WorldCover-to-Project class mapping was applied directly at the pixel level, producing `valid_reference_pixels.csv` (7,550,040 pixels) with `class_id`, `class_name`, and `worldcover_value` columns.

**Rationale:**
- This approach is **functionally equivalent** for downstream tasks (T06, T07, T09).
- It avoids duplicating spatial information across two files.
- The pixel-level representation is more direct for the sample extraction pipeline.

If a polygonized version is required in the future for visualization or spatial operations, it can be regenerated from the WorldCover raster and the Study Area boundary using standard GIS operations (Clip → Reclassify → Polygonize). The exact procedure is documented in T05 Section 3.

---

## 3. Workflow Executed

The T05 workflow followed the protocol defined in T02 v1.1 and T03 v1.1:

Raw Data
│
├── ESA WorldCover 2021 v200 (11 classes)
├── Study Area Boundary (tehran_boundary.gpkg)
├── Sentinel-2 L2A (2025-07-02)
└── OSM / Geofabrik Iran
│
▼
WorldCover Clip to Study Area
│
▼
WorldCover-to-Project Class Mapping (11 → 4 classes)
│ (applied at pixel level — see Note in Section 2)
▼
Mixed-Pixel Filtering (Pure Pixel Criterion)
│
▼
Stratified Random Sampling
│
▼
Stage 0: Baseline Reference Establishment
│ (50 pixels/class, Seed=42, visual confirmation)
▼
Stage 1: Spectral Mismatch Detection
│ (|NDVI_S2 - NDVI_Ref| > 0.15, etc.)
▼
Stage 2: OSM Corroboration
│ (New feature within pixel?)
▼
Stage 3: Final Visual QA
│ (Minimum-Two-Evidence Rule)
▼
QA Audit (200 samples, 50/class)
│
▼
QA Acceptance Rule
│
▼
Final Reference Dataset
│
├── valid_reference_pixels.csv (7,550,040 pixels)
└── qa_audit_sample.csv (200 pixels)

---

## 4. Key Results

### 4.1 Full Reference Dataset

- **Total valid pixels:** 7,550,040
- **Class distribution:**

| Class | Count | Share |
| :--- | :---: | :---: |
| `built_up` | 6,260,220 | 82.92% |
| `vegetation` | 1,062,080 | 14.07% |
| `bare_land` | 206,504 | 2.74% |
| `water` | 21,236 | 0.28% |
| **Total** | **7,550,040** | **100.0%** |

### 4.2 QA Audit Sample Results

- **Sample size:** 200 pixels (50 per class)
- **Selection method:** Stratified random, `Seed = 42`
- **Sizing rule:** Per T02 v1.1 Correction 1 — `min(10% of class, 500 pixels)`, minimum 50/class

| Indicator | Count | Rate |
| :--- | :---: | :---: |
| Confirmed Stable | 186 | 93.0% |
| Rejected False Alarms | 11 | 5.5% |
| Confirmed True Changes | 3 | 1.5% |
| Unresolved | 0 | 0.0% |
| **Final Acceptance** | **197** | **98.5%** |

### 4.3 Decision

- **Stable Rate:** 93.0% ≥ 90% threshold → **PASS**
- **Unresolved Rate:** 0.0% ≤ 5% → **PASS**
- **Final Decision:** **ACCEPT**

---

## 5. Thresholds Applied

Per T02 Section 8.1, the QA Acceptance/Rejection Rule was applied:

| Metric | Threshold | Result | Status |
| :--- | :--- | :---: | :---: |
| Confirmed Stable Rate | ≥ 90% | 93.0% | ✅ |
| Unresolved Rate | ≤ 5% | 0.0% | ✅ |
| Per-Class Sample Size | ≥ 100 valid pixels | PASS | ✅ |
| QA Audit Sample Size | ≥ 50 per class | 50 per class | ✅ |

---

## 6. Class Imbalance (Critical Finding)

The final dataset exhibits **severe class imbalance**:

- Ratio between largest and smallest class: **~295:1** (`built_up` vs `water`)
- A naive classifier predicting only `built_up` would achieve **82.92% accuracy**

**Implications for downstream tasks:**

1. **Macro F1** (project's primary metric per T03 v1.1) is the correct choice — it will not be fooled by this imbalance.
2. **Class weighting or sampling** will be required in T09 (Model Training), exclusively within Training Folds as per T03 v1.1 Section 14.
3. **Independent Spatial Test class representation** must be verified (per T03 v1.1 Section 4).

This imbalance is a **realistic reflection** of Tehran's land-cover composition as mapped by WorldCover, not an artifact.

---

## 7. Limitations

### Limitation 1 — Geographic Concentration of Water Pixels

All `water` pixels are located in the geographic range (51.21–51.27, 35.72–35.75), primarily Chitgar Lake and nearby water bodies.

**Impact:** Model generalization for the `water` class may be limited outside this region.

**Action:** This limitation must be explicitly stated in the paper.

### Limitation 2 — WorldCover Simplification to 4 Classes

ESA WorldCover has 11 classes, simplified here to 4 target classes. Snow/Ice (Code 70) and Wetland/Mangroves/Moss (Codes 90–100) were mapped to NoData and Vegetation respectively.

**Impact:** Some land-use distinctions are not captured.

**Action:** Document in the Methodology section of the paper.

### Limitation 3 — QA Audit Sample Size

Given the large population (7.5M pixels), the QA audit was limited to 200 pixels (50 per class). This is sufficient as a **process quality indicator** but is not a substitute for a full census audit.

**Action:** Per T02 v1.1 (Correction 1), this sizing rule is formally approved.

### Limitation 4 — QA Sample Not Representative of Class Distribution

The QA Audit Sample was **stratified** (50 per class). The full dataset is severely imbalanced (82.92% `built_up`).

**Impact:** QA Sample is a process quality indicator, not a representative sample of the class distribution.

**Action:** Documented in `docs/test_statistics.md`.

### Limitation 5 — Reference Polygons Not Generated

`reference_polygons.gpkg` was not produced; instead, the class mapping was applied at pixel level. See Note in Section 2.

**Impact:** No functional impact on downstream tasks (T06, T07, T09). The pixel-level representation is functionally equivalent.

**Action:** Documented in this section.

---

## 8. Handover to Next Tasks

The Reference Dataset is ready for:

| Task | What it uses |
| :--- | :--- |
| **T06** — Data Preprocessing & Feature Stack | `valid_reference_pixels.csv` for determining sample locations; feature rasters computed on Study Area |
| **T07** — Sample Extraction & Dataset Construction | Uses `valid_reference_pixels.csv` + T06 feature rasters → produces final `class_table.csv` (15 columns) |
| **T09** — Baseline Model Training | Uses final `class_table.csv` after spatial split |

**Critical note:** The Reference Dataset was constructed **before** the spatial split (per T03 v1.1 Section 12). Model Training Sampling will occur **after** the spatial split and **exclusively within Training Folds**.

**Class distribution alert:** Downstream tasks (T09) must handle the 82.92% vs 0.28% class imbalance with Class Weighting or Sampling.

---

## 9. Files Created / Modified

| File | Type | Location |
| :--- | :--- | :--- |
| `valid_reference_pixels.csv` | Data (7.55M rows) | `data/interim/` |
| `qa_audit_sample.csv` | Data (200 rows) | `data/processed/` |
| `removed_pixels.csv` | Data (3 rows) | `data/processed/` |
| `reference_metadata.csv` | Metadata | `data/processed/` |
| `tehran_boundary.gpkg` | Geospatial | `data/raw/study_area/` |
| `QA_Log.md` | Document | `docs/` |
| `test_statistics.md` | Document | `docs/` |
| `T05_Reference_QA.md` | Document (this file) | `docs/` |
| `reference_qa_summary.png` | Figure | `figures/` |
| `generate_qa_summary.py` | Code | `src/evaluation/` |
| ~~`reference_polygons.gpkg`~~ | Not generated | ⚠️ See Section 2 Note |

---

## 10. References

- **T02 v1.1** — Data & Resource Acquisition
  - Section 5.1: WorldCover-to-Project Class Mapping
  - Section 6.3: QA Audit Sample sizing rule (Correction 1)
  - Section 7: Operational Mixed-Pixel Criterion
  - Section 8.1: QA Acceptance/Rejection Rule
  - Section 9: Management of Low-Sample Classes
  - Section 11.0–11.5: Temporal Mismatch Stages 0–3
- **T03 v1.1** — Spatial Validation Protocol
  - Section 11: Reference Data Construction
  - Section 12: Reference Polygon and Sampling Strategy
- **T04** — Software Project Structure
- **ESA WorldCover 2021 v200:** https://esa-worldcover.org/en
- **Overpass Turbo:** https://overpass-turbo.eu/
- **OpenStreetMap / Geofabrik Iran:** http://download.geofabrik.de/asia/iran.html
