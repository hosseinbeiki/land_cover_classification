---
title: "T06 — QA Report"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Approved"
date: "2026-09-26"

---

# T06 — QA Report

**Project:** Tehran Land-Cover Classification  

**Version:** v1.0  

**Date:** 2026-09-26  

**Reviewer:** Validation (self-review)  

**Reference:** T02 v1.1, T03 v1.1, T06

---

## 1. Purpose

This document provides the QA verification for T06 — Data Preprocessing \& Feature Stack Construction. It confirms that the 9 baseline features meet all T06 Acceptance Criteria defined in T02 v1.1 and T03 v1.1.

---

## 2. QA Checklist

### 2.1 Code Review

| # | Check | Result |
| :---: | :--- | :---: |
| 1 | Script exists at `src/data/build_feature_stack.py` | ✅ |
| 2 | Imports: rasterio, numpy, geopandas, pathlib | ✅ |
| 3 | Config import: `from src.utils.config import load_config` | ✅ |
| 4 | Seed reference: uses `random_seed` from config | ✅ |
| 5 | CRS constant = `EPSG:32639` | ✅ |
| 6 | Resolution constant = `10.0` | ✅ |
| 7 | NoData constant = `-9999` | ✅ |
| 8 | LZW compression enabled | ✅ |
| 9 | SCL masking classes: 1, 2, 3, 8, 9, 10, 11 | ✅ |
| 10 | Resampling: Bilinear (bands), Nearest (SCL) | ✅ |
| 11 | Divide-by-zero handled with `np.errstate` | ✅ |

### 2.2 Formula Verification

| # | Index | Formula | Match Rate | Result |
| :---: | :--- | :--- | :---: | :---: |
| 1 | NDVI | `(B8 - B4) / (B8 + B4)` | 100.0000% | ✅ |
| 2 | NDWI | `(B3 - B8) / (B3 + B8)` | 100.0000% | ✅ |
| 3 | NDBI | `(B11 - B8) / (B11 + B8)` | 100.0000% | ✅ |

**Note:** Max diff = 2.98e-8 is float32 numerical precision, not a bug.

### 2.3 Grid Alignment

| # | Check | Result |
| :---: | :--- | :---: |
| 1 | All 9 rasters have CRS = `EPSG:32639` | ✅ |
| 2 | All have Resolution = `10.0 × 10.0` m | ✅ |
| 3 | All have identical Shape = `2908 × 4697` | ✅ |
| 4 | All have identical Transform | ✅ |
| 5 | All have identical Bounds = `(507960.0, 3936050.0, 554930.0, 3965130.0)` | ✅ |
| 6 | All have NoData = `-9999` | ✅ |
| 7 | All have Dtype = `float32` | ✅ |
| 8 | All have Compression = `LZW` | ✅ |

### 2.4 Extent Coverage

| Check | Result |
| :--- | :---: |
| Raster extent covers Study Area | ✅ |
| Study Area bounds: `(508067.4, 3936158.2, 554820.8, 3965022.6)` | |
| Raster bounds: `(507960.0, 3936050.0, 554930.0, 3965130.0)` | |
| Buffer applied: 100m | ✅ |

### 2.5 SCL Masking

| # | Check | Result |
| :---: | :--- | :---: |
| 1 | Masked classes: 1, 2, 3, 8, 9, 10, 11 | ✅ |
| 2 | Retained classes: 4, 5, 6, 7 | ✅ |
| 3 | No neighbor-mean fill | ✅ |
| 4 | Masked pixels set to NoData (-9999) | ✅ |
| 5 | Masked pixels: 32 (0.0002%) | ✅ |
| 6 | Retained pixels: 13,658,844 (99.9998%) | ✅ |

### 2.6 Index Range

| Index | Min | Max | In `[-1, 1]`? |
| :--- | ---: | ---: | :---: |
| NDVI | -0.4587 | 0.6747 | ✅ |
| NDWI | -0.7785 | 0.2835 | ✅ |
| NDBI | -0.3961 | 0.6422 | ✅ |

### 2.7 Statistics

| Feature | Min | Max | Mean | Std |
| :--- | ---: | ---: | ---: | ---: |
| B2 | 1.0 | 24,432.0 | 2,407.66 | 620.57 |
| B3 | 415.0 | 22,064.0 | 2,857.62 | 677.85 |
| B4 | 657.0 | 20,289.0 | 3,213.80 | 781.88 |
| B8 | 1,180.0 | 18,752.0 | 3,839.39 | 694.43 |
| B11 | 1,422.0 | 16,117.69 | 4,306.61 | 715.01 |
| B12 | 1,374.56 | 16,377.19 | 3,932.95 | 775.76 |
| NDVI | -0.4587 | 0.6747 | 0.0937 | 0.0949 |
| NDWI | -0.7785 | 0.2835 | -0.1499 | 0.0835 |
| NDBI | -0.3961 | 0.6422 | 0.0582 | 0.0688 |

### 2.8 Visual QA

| # | Check | Result |
| :---: | :--- | :---: |
| 1 | RGB Composite shows Tehran urban pattern | ✅ |
| 2 | NDVI shows vegetation (parks, green areas) | ✅ |
| 3 | NDWI shows water bodies (Chitgar Lake) | ✅ |
| 4 | NDBI shows built-up areas | ✅ |

**Note:** NDWI shows irrigated farms with slightly positive values — this is a real signal, not an artifact. Documented as a limitation in `T06_Feature_Stack.md`.

---

## 3. Deliverables Verification

| # | File | Expected | Actual | Status |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `B2.tif` | 1 | 1 | ✅ |
| 2 | `B3.tif` | 1 | 1 | ✅ |
| 3 | `B4.tif` | 1 | 1 | ✅ |
| 4 | `B8.tif` | 1 | 1 | ✅ |
| 5 | `B11.tif` | 1 | 1 | ✅ |
| 6 | `B12.tif` | 1 | 1 | ✅ |
| 7 | `NDVI.tif` | 1 | 1 | ✅ |
| 8 | `NDWI.tif` | 1 | 1 | ✅ |
| 9 | `NDBI.tif` | 1 | 1 | ✅ |
| 10 | `preprocessing_log.txt` | 1 | 1 | ✅ |
| 11 | `build_feature_stack.py` | 1 | 1 | ✅ |
| 12 | `T06_Feature_Stack.md` | 1 | 1 | ✅ |

### Supporting Files (not part of T06 mandatory deliverables)

| # | File | Type | Location |
| :---: | :--- | :--- | :--- |
| 1 | `T06_feature_statistics.csv` | Statistics table | `docs/tasks/` |
| 2 | `T06_histograms.png` | Combined figure | `figures/` |
| 3 | `T06_ndvi_histogram.png` | Histogram | `figures/` |
| 4 | `T06_ndwi_histogram.png` | Histogram | `figures/` |
| 5 | `T06_ndbi_histogram.png` | Histogram | `figures/` |
| 6 | `T06_rgb_composite.png` | True Color map | `figures/` |
| 7 | `T06_ndvi_map.png` | Index map | `figures/` |
| 8 | `T06_ndwi_map.png` | Index map (Blues) | `figures/` |
| 9 | `T06_ndwi_map_diverging.png` | Index map (RdBu) | `figures/` |
| 10 | `T06_ndwi_water_mask.png` | Water mask (threshold) | `figures/` |
| 11 | `T06_ndbi_map.png` | Index map | `figures/` |

These files support the T06 documentation but are not required for T07 handover.

---

## 4. QA Result

| Category | Result |
| :--- | :---: |
| Code Review | ✅ PASS |
| Formula Verification | ✅ PASS |
| Grid Alignment | ✅ PASS |
| SCL Masking | ✅ PASS |
| Index Range | ✅ PASS |
| Statistics | ✅ PASS |
| Visual QA | ✅ PASS |
| Deliverables | ✅ PASS |
| **Overall** | **✅ PASS** |

---

## 5. Conclusion

All T06 Acceptance Criteria have been satisfied. The 9-feature Feature Stack is verified and approved.

**The Feature Stack is ready for T07 — Sample Extraction.**

---

## 6. Known Limitations

| # | Limitation | Impact |
| :---: | :--- | :--- |
| 1 | NDWI shows irrigated farms with positive values | May cause Water/Vegetation confusion in classification |
| 2 | SCL scene was nearly cloud-free (only 32 masked pixels) | No cloud-related errors |
| 3 | B11/B12 resampled with Bilinear (20m → 10m) | Slight smoothing of spectral values |

**These limitations are documented in `T06_Feature_Stack.md`.**

---

## 7. References

- **T02 v1.1** — Data \& Resource Acquisition

- **T03 v1.1** — Spatial Validation Protocol

- **T06** — Task document

- **`docs/tasks/T06_Feature_Stack.md`** — Full documentation

- **`docs/tasks/T06_feature_statistics.csv`** — Statistics table

---

## 8. Sign-off

| Role | Name | Date | Status |
| :--- | :--- | :--- | :---: |
| Reviewer | (self-review) | 2026-09-26 | ✅ |
| Project Lead | | | ⏳ |
