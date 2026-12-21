---
title: "T06 — Data Preprocessing \& Feature Stack Construction"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Completed"
date: "2026-09-26"

---

# T06 — Data Preprocessing \& Feature Stack Construction

**Project:** Tehran Land-Cover Classification  

**Version:** v1.0  

**Date:** 2026-09-26  

**Reference:** T02 v1.1, T03 v1.1, T04

---

## 1. Purpose

This document reports the completion of T06, which built the 9-feature baseline Feature Stack (6 spectral bands + 3 indices) for the Tehran Land-Cover Classification project.

The Feature Stack is constructed on the **Tehran Study Area** with a **uniform 10m grid** in **EPSG:32639**, and serves as the direct input to T07 (Sample Extraction).

---

## 2. Data Sources

### 2.1 Sentinel-2 Level-2A

| Field | Value |
| :--- | :--- |
| Satellite | Sentinel-2A |
| Processing Level | Level-2A |
| Product ID | `S2A_MSIL2A_20250702T072321_N0511_R006_T39SWV_20250702T104818` |
| Tile ID | `T39SWV` |
| Granule ID | `L2A_T39SWV_A052370_20250702T072413` |
| Acquisition Date | 2025-07-02 |
| Acquisition Time | 07:23:21 UTC |
| Processing Baseline | N0511 |
| Relative Orbit | R006 |
| Cloud Cover (metadata) | ≤ 10% |
| Source | Copernicus Data Space Ecosystem (CDSE) |
| Download Date | 2026-09-22 |
| Local Path | `data/raw/sentinel2/S2A_...SAFE/` (gitignored) |

### 2.2 Study Area

| Field | Value |
| :--- | :--- |
| File | `tehran_boundary.gpkg` |
| Source | Overpass Turbo (OSM) |
| CRS | EPSG:32639 (UTM Zone 39N) |
| Bounds | `(508067.4, 3936158.2, 554820.8, 3965022.6)` |
| Local Path | `data/raw/study_area/` |

---

## 3. Reference Grid

A single, uniform 10m grid is used for all 9 rasters:

| Parameter | Value |
| :--- | :--- |
| CRS | EPSG:32639 |
| Resolution | 10.0 × 10.0 m |
| Width × Height | 4697 × 2908 |
| Total Pixels | 13,658,876 |
| Origin (top-left) | X = 507,960.0 , Y = 3,965,130.0 |
| Bounds | `(507960.0, 3936050.0, 554930.0, 3965130.0)` |
| Study Area Coverage | ✅ Fully covered |

**Note:** The grid includes a 100m buffer around the Study Area to ensure complete coverage during rasterization and to avoid edge effects in downstream operations.

---

## 4. Preprocessing Steps

The preprocessing pipeline (`src/data/build_feature_stack.py`) executes the following steps:

### 4.1 Band Loading

Loaded from SAFE granule `IMG_DATA/`:

| Band | Native Resolution | Source File |
| :--- | :---: | :--- |
| B02 (Blue) | 10m | `R10m/...B02_10m.jp2` |
| B03 (Green) | 10m | `R10m/...B03_10m.jp2` |
| B04 (Red) | 10m | `R10m/...B04_10m.jp2` |
| B08 (NIR) | 10m | `R10m/...B08_10m.jp2` |
| B11 (SWIR1) | 20m | `R20m/...B11_20m.jp2` |
| B12 (SWIR2) | 20m | `R20m/...B12_20m.jp2` |
| SCL | 20m | `R20m/...SCL_20m.jp2` |

### 4.2 Resampling

| Band | Method | Target Resolution |
| :--- | :--- | :---: |
| B02, B03, B04, B08 | Native (no resampling) | 10m |
| B11, B12 | **Bilinear** | 10m |
| SCL | **Nearest Neighbor** | 10m |

**Rationale:**

- **Bilinear** for spectral bands to preserve continuous reflectance values.

- **Nearest Neighbor** for SCL to preserve categorical class values (no interpolation between class codes).

### 4.3 SCL Cloud Masking

Per T02 v1.1 Section 3.1, the following SCL classes were masked (converted to NoData):

| SCL Value | Class Name | Status |
| :---: | :--- | :---: |
| 1 | Saturated/Defective | Masked |
| 2 | Dark Area / Shadows | Masked |
| 3 | Cloud Shadows | Masked |
| 8 | Cloud Medium Probability | Masked |
| 9 | Cloud High Probability | Masked |
| 10 | Thin Cirrus | Masked |
| 11 | Snow / Ice | Masked |

**Retained classes:**

- 4 (Vegetation)

- 5 (Not Vegetated)

- 6 (Water)

- 7 (Unclassified)

### 4.4 SCL Masking Statistics (on Tehran Extent)

Distribution of SCL values **after** reprojecting to the 10m reference grid, restricted to the Study Area extent:

| SCL Value | Class Name | Pixel Count | Percentage | Status |
| :---: | :--- | ---: | ---: | :---: |
| 2 | Dark Area / Shadows | 32 | 0.0002% | Masked |
| 4 | Vegetation | 336,126 | 2.4609% | Kept |
| 5 | Not Vegetated | 13,320,394 | 97.5219% | Kept |
| 6 | Water | 804 | 0.0059% | Kept |
| 7 | Unclassified | 1,520 | 0.0111% | Kept |
| **Total valid pixels** | | **13,658,876** | **100.0%** | |
| **Masked pixels** | | **32** | **0.0002%** | |
| **Kept pixels** | | **13,658,844** | **99.9998%** | |

**Observation:** The Sentinel-2 scene is essentially cloud-free over Tehran. Native-tile analysis showed clouds (Classes 8, 9) and snow (Class 11) present elsewhere in the tile, but **not within the Study Area extent**.

### 4.5 Spectral Index Calculation

Per T02 v1.1 Section 3.4:

| Index | Formula | Sentinel-2 Bands |
| :--- | :--- | :--- |
| **NDVI** | `(B8 - B4) / (B8 + B4)` | B8 (NIR), B4 (Red) |
| **NDWI** | `(B3 - B8) / (B3 + B8)` | B3 (Green), B8 (NIR) — McFeeters 1996 |
| **NDBI** | `(B11 - B8) / (B11 + B8)` | B11 (SWIR1), B8 (NIR) |

**Divide-by-zero handling:** `np.errstate(divide='ignore', invalid='ignore')` used to suppress warnings during calculation; resulting NaN values are handled downstream.

### 4.6 Water Mask Calculation

A binary Water Mask was added to the Feature Stack to address false positives from blue metallic roofs and irrigated agricultural fields.

**Formula:**

Water_Mask = (NDWI > 0) AND (B11 < 2500) AND (B2 < 1800)

**Rationale:**

- **NDWI > 0:** Water-like spectral signature
- **B11 < 2500:** Low SWIR reflectance (water absorbs SWIR; blue roofs reflect)
- **B2 < 1800:** Low blue reflectance (water is dark; blue roofs are bright)

**Thresholds derived from T07 diagnostic:**
- Water class means: B11 = 1555, B2 = 1306
- Non-water class means: B11 > 3800, B2 > 2000

**Output:** `Water_Mask.tif` (uint8: 0 = non-water, 1 = water, 255 = NoData)

**Result:** 15,717 water pixels (~1.6 km²) — consistent with actual water bodies in Tehran.

---

## 5. Output Rasters

All 10 rasters are stored in `data/interim/features/`:

| File | Type | Dtype | NoData | CRS |
| :--- | :--- | :---: | :---: | :---: |
| `B2.tif` ... `B12.tif` | Spectral band | float32 | -9999 | EPSG:32639 |
| `NDVI.tif`, `NDWI.tif`, `NDBI.tif` | Index | float32 | -9999 | EPSG:32639 |
| `Water_Mask.tif` | Binary mask | uint8 | 255 | EPSG:32639 |

**Common profile:**

Driver: GTiff

Compression: LZW

CRS: EPSG:32639

Shape: 2908 × 4697

Resolution: 10.0 × 10.0 m

NoData: -9999.0

---

## 6. Statistics

### 6.1 Spectral Bands

| Band | Min | Max | Mean | Std |
| :--- | ---: | ---: | ---: | ---: |
| B2 | 1.0 | 24,432.0 | 2,407.66 | 620.57 |
| B3 | 415.0 | 22,064.0 | 2,857.62 | 677.85 |
| B4 | 657.0 | 20,289.0 | 3,213.80 | 781.88 |
| B8 | 1,180.0 | 18,752.0 | 3,839.39 | 694.43 |
| B11 | 1,422.0 | 16,117.69 | 4,306.61 | 715.01 |
| B12 | 1,374.56 | 16,377.19 | 3,932.95 | 775.76 |

### 6.2 Spectral Indices

| Index | Min | Max | Mean | Std | In `[-1, 1]`? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| NDVI | -0.4587 | 0.6747 | 0.0937 | 0.0949 | ✅ |
| NDWI | -0.7785 | 0.2835 | -0.1499 | 0.0835 | ✅ |
| NDBI | -0.3961 | 0.6422 | 0.0582 | 0.0688 | ✅ |

**Interpretation:**

- **NDVI** positive mean (0.09) — reflects Tehran's vegetation mixed with built-up areas.

- **NDWI** negative mean (−0.15) — reflects scarcity of open water.

- **NDBI** small positive mean (0.06) — consistent with dominance of built-up/bare surfaces.

---

## 7. QA Verification

| # | Check | Result |
| :---: | :--- | :---: |
| 1 | 9 rasters produced | ✅ |
| 2 | CRS = EPSG:32639 on all | ✅ |
| 3 | Resolution = 10m on all | ✅ |
| 4 | Grid alignment (shape, transform, bounds) identical | ✅ |
| 5 | Extent covers Study Area | ✅ |
| 6 | NoData = -9999 on all | ✅ |
| 7 | NDVI/NDWI/NDBI within `[-1, 1]` | ✅ |
| 8 | SCL masking applied correctly | ✅ |
| 9 | `preprocessing_log.txt` written | ✅ |
| 10 | `build_feature_stack.py` reproducible | ✅ |

**Result:** **PASS** — All T06 Acceptance Criteria satisfied.

---

## 7.5 Known Limitations

| # | Limitation | Impact | Documented in |
| :---: | :--- | :--- | :--- |
| 1 | NDWI shows irrigated farms with positive values | May cause Water/Vegetation confusion in classification | `T06_QA_Report.md` Section 6 |
| 2 | SCL scene was nearly cloud-free (only 32 masked pixels) | No cloud-related errors; no impact on results | — |
| 3 | B11/B12 resampled with Bilinear (20m → 10m) | Slight smoothing of spectral values | `T06_QA_Report.md` Section 6 |

### Detailed Notes

**Limitation 1 — NDWI Signature of Irrigated Farms**

The NDWI signature of irrigated farms in southern Tehran is spectrally similar to open water bodies. This is a **real land-surface phenomenon**, not a data artifact.

- **Spectral evidence:** NDWI > 0.0 occurs in both water bodies and heavily irrigated agricultural plots.
- **Impact on T09:** May require class-weighting or additional spectral features (e.g., B11/B12 combinations) to distinguish Water from irrigated Vegetation.
- **Mitigation:** During T07 sample extraction, the `worldcover_value` will be preserved to allow further analysis if needed.

**Limitation 2 — Nearly Cloud-Free Scene**

Only 32 pixels were masked by SCL masking (0.0002% of the Study Area). This means:
- The 2025-07-02 Sentinel-2 acquisition was essentially cloud-free over Tehran.
- No cloud-related errors are expected in the Feature Stack.
- This is a **positive** result, not a limitation.

**Limitation 3 — Bilinear Resampling of B11/B12**

B11 and B12 were originally at 20m resolution and were resampled to 10m using Bilinear interpolation.

- **Rationale:** Bilinear preserves continuous spectral values (as per T02 v1.1 Section 3.2).
- **Trade-off:** Slight smoothing of spectral values compared to the native 20m data.
- **Alternative considered:** Nearest Neighbor was rejected because it would produce blocky artifacts.

These limitations must be considered during T09 (Model Training) and reported in the final paper.

---

## 8. Handover to T07

The Feature Stack is ready for **T07 — Sample Extraction \& Dataset Construction**.

**T07 will:**

1. Load `data/interim/valid_reference_pixels.csv` (7,550,040 pixel locations)

2. Sample the 9 Feature Stack rasters at those coordinates

3. Produce the final `data/processed/class_table.csv` with 15 columns:

| Column | Source |
| :--- | :--- |
| `pixel_id`, `class_id`, `class_name`, `x`, `y`, `worldcover_value` | T05 |
| `B2`, `B3`, `B4`, `B8`, `B11`, `B12` | T06 |
| `NDVI`, `NDWI`, `NDBI` | T06 |

---

## 9. Files Created / Modified

| File | Type | Location | Git Status |
| :--- | :--- | :--- | :---: |
| `build_feature_stack.py` | Script | `src/data/` | ✅ Commit |
| `B2.tif` ... `NDBI.tif` | Raster (9 files) | `data/interim/features/` | ❌ Gitignored |
| `preprocessing_log.txt` | Log | `data/interim/features/` | ✅ Commit |
| `T06_Feature_Stack.md` | Document | `docs/tasks/` | ✅ Commit |

---

## 10. References

- **T02 v1.1** — Data \& Resource Acquisition

  - Section 3.1: Sentinel-2 Scene Selection Protocol

  - Section 3.2: Spatial Resolution and Resampling

  - Section 3.3: Data Access and Cloud Masking

  - Section 3.4: Spectral Index Formulas

- **T03 v1.1** — Spatial Validation Protocol

  - Section 2.1: 9-feature baseline

  - Section 10: Integrated Preprocessing Roadmap

- **T04** — Software Project Structure

- **T05** — Reference Label Construction

- **Sentinel-2 Documentation:** https://sentinel.esa.int/

- **rasterio Documentation:** https://rasterio.readthedocs.io/
