---
title: "T07 — Sample Extraction & Dataset Construction"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Completed"
date: "2026-10-09"
---

# T07 — Sample Extraction & Dataset Construction

**Project:** Tehran Land-Cover Classification  
**Version:** v1.0  
**Date:** 2026-10-09  
**Reference:** T02 v1.1, T03 v1.1, T05, T06, T07

---

## 1. Purpose

This document reports the completion of T07, which extracted 10 feature values from the T06 Feature Stack at 7,550,040 reference pixel locations (T05) and produced the final training dataset.

**Output:** `data/processed/class_table_final.csv`

---

## 2. Input Data

### 2.1 Reference Pixels (T05)

| Field | Value |
| :--- | :--- |
| File | `data/interim/valid_reference_pixels.csv` |
| Size | 412 MB |
| Rows | 7,550,040 |
| Columns | 6 (`pixel_id`, `class_id`, `class_name`, `x`, `y`, `worldcover_value`) |
| CRS | EPSG:4326 (lon/lat) |

### 2.2 Feature Stack (T06)

| Field | Value |
| :--- | :--- |
| Directory | `data/interim/features/` |
| Features | 10 (6 bands + 3 indices + 1 water mask) |
| CRS | EPSG:32639 |
| Resolution | 10m × 10m |
| Shape | 2908 × 4697 |

**Feature list:**
- Spectral bands: B2, B3, B4, B8, B11, B12
- Indices: NDVI, NDWI, NDBI
- Water Mask: Water_Mask (uint8)

---

## 3. Extraction Script

**File:** `src/data/extract_samples.py`

### 3.1 Workflow

1. Load `valid_reference_pixels.csv` (7,550,040 rows)
2. Detect CRS by coordinate range → reproject from EPSG:4326 to EPSG:32639
3. Open 10 rasters from `data/interim/features/`
4. Extract features in chunks of 100,000 (memory management)
5. Apply NoData handling (`-9999` → `NaN`)
6. Reorder columns per T07 schema
7. Save to `data/processed/class_table.csv`

### 3.2 Key Parameters

| Parameter | Value |
| :--- | :--- |
| CHUNK_SIZE | 100,000 |
| SOURCE_CRS | EPSG:4326 |
| TARGET_CRS | EPSG:32639 |
| RANDOM_SEED | 42 (from config) |
| Execution time | ~41 minutes |

---

## 4. Post-Processing

### 4.1 NaN Removal

**Issue:** 4 rows had NaN values (P_640640, P_640641, P_640642, P_640643).  
**Cause:** These pixels are located within the SCL-masked region (SCL class 2 = Dark Area/Shadows).  
**Action:** Removed from dataset → 7,550,036 rows remaining.

**File:** `data/processed/class_table_clean.csv`

### 4.2 Deduplication

**Issue:** 4,113,197 rows shared the same 10×10m pixel with another row (29% of total).  
**Cause:** Sampling interval (~7.5 × 9.2 m) is smaller than pixel size (10m), so adjacent samples fall within the same pixel.

**Verification:**
- Sampled 10,000 multi-record pixels
- **100% Same class** → No label conflicts
- **0% Different class** → No ambiguous pixels

**Action:** Deduplicated by keeping first record per pixel.

**File:** `data/processed/class_table_final.csv`

---

## 5. Final Dataset

### 5.1 Statistics

| Field | Value |
| :--- | :--- |
| **Total rows** | **5,363,485** |
| **Total columns** | **16** |
| Missing values | 0 |
| Duplicate `pixel_id` | 0 |
| Duplicate `(x,y)` | 0 |

### 5.2 Column Schema (16 columns)

| # | Column | Source | Type |
| :---: | :--- | :--- | :--- |
| 1 | `pixel_id` | T05 | string |
| 2 | `class_id` | T05 | int |
| 3 | `class_name` | T05 | string |
| 4 | `x` | T05 | float (UTM) |
| 5 | `y` | T05 | float (UTM) |
| 6 | `worldcover_value` | T05 | int |
| 7 | `B2` | T06 | float |
| 8 | `B3` | T06 | float |
| 9 | `B4` | T06 | float |
| 10 | `B8` | T06 | float |
| 11 | `B11` | T06 | float |
| 12 | `B12` | T06 | float |
| 13 | `NDVI` | T06 | float |
| 14 | `NDWI` | T06 | float |
| 15 | `NDBI` | T06 | float |
| 16 | `Water_Mask` | T06 | uint8 |

### 5.3 Class Distribution

| Class | Count | Share |
| :--- | ---: | ---: |
| `built_up` | 4,421,806 | 82.44% |
| `vegetation` | 771,175 | 14.38% |
| `bare_land` | 155,497 | 2.90% |
| `water` | 15,007 | 0.28% |
| **Total** | **5,363,485** | **100.0%** |

### 5.4 Water Mask Distribution

| Value | Meaning | Count | Share |
| :---: | :--- | ---: | ---: |
| 0 | Non-water | 5,349,177 | 99.7332% |
| 1 | Water | 14,308 | 0.2668% |

**Water class recall:** 14,308 / 15,007 = **95.34%**

---

## 6. Known Notes

1. **CRS transformation:** x,y coordinates are now in EPSG:32639 (UTM 39N) in meters, converted from EPSG:4326.
2. **Class imbalance:** `water` is only 0.28% of dataset — needs handling in T09.
3. **High reflectance values:** ~0.057% of rows have B2 > 10,000 (bright metallic surfaces). Flagged but retained.

---

## 7. Handover to T08 / T09

The final dataset is ready for:
- **T08** — EDA & Feature Analysis
- **T09** — Model Training (with Spatial Block split)

---

## 8. Files Created

| File | Status |
| :--- | :---: |
| `src/data/extract_samples.py` | ✅ |
| `data/processed/class_table.csv` | ✅ (intermediate) |
| `data/processed/class_table_clean.csv` | ✅ (NaN removed) |
| `data/processed/class_table_final.csv` | ✅ (final, gitignored) |
| `data/processed/extraction_log.txt` | ✅ |

---

## 9. References

- **T02 v1.1** — Data & Resource Acquisition
- **T03 v1.1** — Spatial Validation Protocol (Section 12)
- **T05** — Reference Label Construction
- **T06** — Feature Stack Construction
- **T07** — Task document
