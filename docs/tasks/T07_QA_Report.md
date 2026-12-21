---
title: "T07 — QA Report"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Approved"
date: "2026-10-09"

---

# T07 — QA Report

**Project:** Tehran Land-Cover Classification  

**Version:** v1.0  

**Date:** 2026-10-09  

**Reviewer:** Validation (self-review)  

**Reference:** T02 v1.1, T03 v1.1, T05, T06, T07

---

## 1. Purpose

This document provides QA verification for T07 — Sample Extraction \& Dataset Construction. It confirms that the final dataset meets all T07 Acceptance Criteria.

---

## 2. QA Checklist

### 2.1 Row Count

| Check | Expected | Actual | Result |
| :--- | ---: | ---: | :---: |
| Raw extraction rows | 7,550,040 | 7,550,040 | ✅ |
| After NaN removal | 7,550,036 | 7,550,036 | ✅ |
| After deduplication | 5,363,485 | 5,363,485 | ✅ |

### 2.2 Column Schema

| Check | Expected | Actual | Result |
| :--- | :---: | :---: | :---: |
| Column count | 16 | 16 | ✅ |
| Column order | T07 schema | Matches | ✅ |
| Water_Mask present | Yes | Yes | ✅ |

### 2.3 Data Quality

| Check | Criterion | Result |
| :--- | :--- | :---: |
| Missing values | 0 | ✅ |
| Duplicate `pixel_id` | 0 | ✅ |
| Duplicate `(x, y)` | 0 | ✅ |
| NDVI range | `[-1, 1]` | ✅ |
| NDWI range | `[-1, 1]` | ✅ |
| NDBI range | `[-1, 1]` | ✅ |
| Water_Mask values | 0 or 1 | ✅ |

### 2.4 Class Distribution

| Check | Criterion | Result |
| :--- | :--- | :---: |
| All 4 classes present | Yes | ✅ |
| Minimum ≥100 samples/class | Yes | ✅ |
| Distribution matches T05 | Within 1% | ✅ |

### 2.5 Coordinate System

| Check | Expected | Actual | Result |
| :--- | :--- | :---: | :---: |
| CRS | EPSG:32639 | EPSG:32639 | ✅ |
| Units | Meters | Meters | ✅ |
| Range x | 508,081 – 554,805 | Match | ✅ |
| Range y | 3,936,177 – 3,964,984 | Match | ✅ |

---

## 3. NaN Investigation

### 3.1 Identified Pixels

| Pixel ID | Class | x | y | Cause |
| :--- | :--- | ---: | ---: | :--- |
| P_640640 | vegetation | 538,623 | 3,960,108 | SCL-masked |
| P_640641 | vegetation | 538,631 | 3,960,108 | SCL-masked |
| P_640642 | vegetation | 538,638 | 3,960,108 | SCL-masked |
| P_640643 | vegetation | 538,646 | 3,960,108 | SCL-masked |

**Finding:** These pixels fall within the SCL-masked region (SCL class 2). Their NaN status originates from T06 Feature Stack, not the extraction script.

**Action:** Removed from final dataset.

---

## 4. Duplicate Pixel Investigation

### 4.1 Scope

| Metric | Value |
| :--- | ---: |
| Total rows (before dedup) | 7,550,036 |
| Unique pixels | 5,363,485 |
| Multi-record pixels | 1,926,646 |
| Records in multi-pixel | 4,113,197 |
| Records to remove | 2,186,551 |

### 4.2 Class Consistency

| Check | Sample size | Same class | Different class |
| :--- | ---: | :---: | :---: |
| Multi-record pixels | 10,000 | 100.00% | 0.00% |

**Conclusion:** No label conflicts. The duplicates result from sampling interval (~7.5 × 9.2 m) being smaller than pixel size (10m).

**Action:** Deduplicated by keeping first record per pixel.

---

## 5. Water Mask Verification

### 5.1 Accuracy (before dedup)

| Class | Water_Mask=0 | Water_Mask=1 | Recall |
| :--- | ---: | ---: | :---: |
| `water` | 998 | 20,238 | **95.30%** |
| `vegetation` | 1,062,033 | 43 | — |
| `built_up` | 6,260,201 | 19 | — |
| `bare_land` | 206,498 | 6 | — |

**False positives (non-water):** 68 (0.0009%)

**Missed water:** 998 (4.7%)

**Conclusion:** Water Mask is highly accurate and useful for classification.

---

## 6. QA Result

| Category | Result |
| :--- | :---: |
| Row count | ✅ PASS |
| Column schema | ✅ PASS |
| Data quality | ✅ PASS |
| Class distribution | ✅ PASS |
| Coordinate system | ✅ PASS |
| NaN handling | ✅ PASS |
| Duplicate handling | ✅ PASS |
| Water Mask accuracy | ✅ PASS |
| **Overall** | **✅ PASS** |

---

## 7. Conclusion

All T07 Acceptance Criteria satisfied. The final dataset `class_table_final.csv` (5,363,485 rows × 16 columns) is verified and ready for T08 (EDA) and T09 (Model Training).

---

## 8. Sign-off

| Role | Name | Date | Status |
| :--- | :--- | :--- | :---: |
| Reviewer | Validation (self-review) | 2026-10-09 | ✅ |
| Project Lead | Hossein | 2026-10-09 | ✅ |
