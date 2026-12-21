---
title: "T02 — Data & Resource Acquisition"
project: "Tehran Land-Cover Classification"
version: "v1.1"
status: "Approved"
date: "2026-09-19"
---

# T02 — Data & Resource Acquisition

## Table of Contents

- [1. Executive Summary](#1-executive-summary)
- [2. Final Dataset Decision Matrix](#2-final-dataset-decision-matrix)
- [3. Primary Dataset: Sentinel-2 Level-2A](#3-primary-dataset-sentinel-2-level-2a)
  - [3.1 Operational Sentinel-2 Scene Selection Protocol](#31-operational-sentinel-2-scene-selection-protocol)
  - [3.2 Spatial Resolution and Resampling](#32-spatial-resolution-and-resampling)
  - [3.3 Data Access and Cloud Masking](#33-data-access-and-cloud-masking)
  - [3.4 Spectral Index Formulas](#34-spectral-index-formulas)
- [4. Official Data Access Sources](#4-official-data-access-sources)
- [5. Reference Data: WorldCover and OSM](#5-reference-data-worldcover-and-osm)
- [6. Stratified Sampling and Visual QA](#6-stratified-sampling-and-visual-qa)
- [7. Operational Mixed-Pixel Criterion](#7-operational-mixed-pixel-criterion)
- [8. Visual QA Process](#8-visual-qa-process)
- [9. Management of Low-Sample Classes](#9-management-of-low-sample-classes)
- [10. Final Training Candidate Dataset](#10-final-training-candidate-dataset)
- [11. Temporal Mismatch: WorldCover vs. Sentinel-2](#11-temporal-mismatch-worldcover-vs-sentinel-2)
- [12. Topographic Auxiliary Data: Copernicus DEM GLO-30](#12-topographic-auxiliary-data-copernicus-dem-glo-30)
- [13. Data QA/QC and Data Management Protocol](#13-data-qaqc-and-data-management-protocol)
- [14. Metadata and Provenance](#14-metadata-and-provenance)
- [15. Anticipated Challenges, Scientific Limitations, and Summary](#15-anticipated-challenges-scientific-limitations-and-summary)
- [16. Final Summary](#16-final-summary)

## 1. Executive Summary

The primary data source for this project is **Sentinel-2 Level-2A**. It was selected because of its suitable spatial resolution, multispectral capability, and availability of SWIR bands B11 and B12, which support discrimination of the project's four target land-cover classes.

For training-label generation, **ESA WorldCover 2021 v200** at 10 m spatial resolution is used as a **Label Proxy**. It is never treated as independent Ground Truth and must be refined through the project's QA/QC procedures.

**Copernicus DEM (GLO-30)** is used to derive three DEM-derived features: **Elevation, Slope, and Topographic Texture**. These are treated as **Candidate Model Predictors**. Their final inclusion in the model is determined only after the approved Ablation Study and/or Feature Selection. None of these three features is considered a confirmed final predictor at this stage.

**OpenStreetMap (OSM)** data obtained from **Geofabrik** are used for quality control, feature matching, and reference-sample refinement.

**Estimated total raw data volume:** approximately 5–7 GB (Sentinel-2 ~4 GB, DEM ~1 GB, WorldCover ~500 MB, OSM ~100 MB).

## 2. Final Dataset Decision Matrix

| # | Dataset | Primary Role | Main Specifications | Final Decision | Rationale |
|---|---------|-------------|---------------------|----------------|-----------|
| 1 | Sentinel-2 Level-2A | Primary data / Feature Stack | Multispectral; 10/20/60 m resolution | Selected | Provides the project's spectral features, including B2, B3, B4, B8, B11, and B12. It also supports NDVI, NDWI, and NDBI derivation and potential developmental use of Red Edge bands. |
| 2 | ESA WorldCover 2021 v200 | Auxiliary source for label generation / Label Proxy | Global land cover; 10 m resolution | Selected with limitations | Suitable for initial reference generation and sampling, but not independent or absolute Ground Truth. Samples require QA and visual refinement. |
| 3 | Copernicus DEM GLO-30 | Auxiliary data / Candidate Model Predictors | Global DEM; tiles covering the Study Area | Developmental selection | Used to derive Elevation, Slope, and Topographic Texture. These remain Candidate Model Predictors pending the approved Ablation Study and/or Feature Selection. |
| 4 | OpenStreetMap / Geofabrik Iran | Vector data for quality control and reference-label refinement | Vector data including Buildings, Roads, Waterways, POIs, and other features | Auxiliary selection | Useful for matching built features, controlling Built-up samples, and spatial checking of selected classes. Coverage and completeness are not uniform across the Study Area. |
| 5 | MODIS Land Cover | Global land-cover data | Approximately 500 m resolution | Rejected | Spatial resolution is unsuitable for detailed urban classification in Tehran and increases the probability of Mixed Pixels. |
| 6 | Landsat-8/9 | Alternative multispectral data | Approximately 30 m resolution | Secondary alternative | Valid and freely available, but its spatial resolution is lower than Sentinel-2; therefore it is not the primary dataset for this project. |

## 3. Primary Dataset: Sentinel-2 Level-2A

Based on the project requirements and the need to distinguish four land-cover classes—**Water, Vegetation, Built-up, and Bare Land**—six Sentinel-2 bands together with three standard indices form the baseline Feature Stack.

The six base spectral bands are:

- B2 (Blue)
- B3 (Green)
- B4 (Red)
- B8 (NIR)
- B11 (SWIR)
- B12 (SWIR)

These provide information for identifying water, vegetation, and built surfaces. The actual importance of each band must be evaluated during **EDA** and **Feature Importance** analysis.

Three standard indices are also included:

- NDVI (Normalized Difference Vegetation Index)
- NDWI (Normalized Difference Water Index)
- NDBI (Normalized Difference Built-up Index)

In addition, **Elevation, Slope, and Topographic Texture** are considered Candidate Model Predictors derived from DEM data. Their final inclusion is determined by the approved Ablation Study and/or Feature Selection.

### 3.1 Operational Sentinel-2 Scene Selection Protocol

The primary imagery represents **summer 2025**, with **July 2025** as the priority acquisition month.

The official CDSE STAC catalogue supports spatial intersection, temporal filtering, cloud-cover filtering, and sorting for the `sentinel-2-l2a` collection. The reproducible search definition for this project is:

| Parameter | Final rule |
|-----------|------------|
| Collection | `sentinel-2-l2a` (Sentinel-2 Level-2A) |
| AOI | Official project Study Area polygon (`data/raw/study_area/tehran_boundary.gpkg`) |
| Target period | `2025-07-01` through `2025-07-31` |
| Priority | July 2025; the July window is the operational target, not merely a preference |
| Metadata cloud cover | `eo:cloud_cover <= 10` |
| Spatial criterion | Scene/Tile must intersect the Study Area |
| Primary ranking | Lowest metadata cloud cover |
| Tie-break 1 | Greatest valid Study Area coverage after SCL masking |
| Tie-break 2 | Acquisition date |
| Recorded identifiers | Product ID, Tile ID, acquisition datetime, processing baseline/version, cloud cover, AOI coverage, source URL/query |
| Pixel QA | SCL masking is mandatory after Scene selection |

**SCL Masking Rules:**
The following SCL classes are masked and removed:
- `1` (Saturated/Defective)
- `2` (Dark Area / Shadows – but specifically cloud shadows)
- `3` (Cloud Shadows)
- `8` (Cloud Medium Probability)
- `9` (Cloud High Probability)
- `10` (Thin Cirrus)
- `11` (Snow/Ice)

Valid classes retained:
- `4` (Vegetation)
- `5` (Not vegetated)
- `6` (Water)
- `7` (Unclassified — retained)

If no July 2025 L2A Scene satisfies the `<=10%` metadata cloud-cover criterion, the project must **not silently substitute another month**. The acquisition log must record the failure and the team must explicitly approve the fallback rule before another date range is used.

### 3.2 Spatial Resolution and Resampling

- 20 m B11 and B12 are resampled to 10 m using **Bilinear** interpolation.
- Categorical data such as WorldCover are resampled using **Nearest Neighbor**.
- Final Feature Stack is constructed on a **10 m Final Analysis Grid**.

### 3.3 Data Access and Cloud Masking

Sentinel-2 data are obtained from the official **Copernicus Data Space Ecosystem (CDSE)**. Pixels affected by cloud, cloud shadow, or NoData are identified using the SCL band and masked according to the rules above. Filling removed pixels using the mean of neighboring pixels is rejected.

### 3.4 Spectral Index Formulas

All spectral indices are calculated using the following standardized formulas with Sentinel-2 Level-2A Surface Reflectance bands:

| Index | Formula | Sentinel-2 Bands | Reference |
|-------|---------|------------------|-----------|
| **NDVI** | `(NIR - Red) / (NIR + Red)` | B8 (NIR), B4 (Red) | Rouse et al., 1974 |
| **NDWI** | `(Green - NIR) / (Green + NIR)` | B3 (Green), B8 (NIR) | McFeeters, 1996 |
| **NDBI** | `(SWIR1 - NIR) / (SWIR1 + NIR)` | B11 (SWIR1), B8 (NIR) | Zha et al., 2003 |

**Rationale for NDWI selection:**
The McFeeters (1996) definition `(Green - NIR) / (Green + NIR)` is selected because it is specifically designed for surface water detection and is the most widely used formula for water-body mapping in urban land-cover studies. Alternative NDWI definitions (e.g., Gao 1996 for vegetation water content) are not used because they are less sensitive to open water surfaces in the Tehran context.

## 4. Official Data Access Sources

| Dataset | Official Source / Download |
|---------|------------------------------|
| Sentinel-2 Level-2A | `https://dataspace.copernicus.eu` — Copernicus Browser or API |
| ESA WorldCover 2021 v200 | `https://esa-worldcover.org/en` |
| Copernicus DEM GLO-30 | `https://dataspace.copernicus.eu` — Copernicus Data Space; alternative public source: `https://registry.opendata.aws/copernicus-dem/` |
| OpenStreetMap / Geofabrik Iran | `http://download.geofabrik.de/asia/iran.html` |

## 5. Reference Data: WorldCover and OSM

### 5.1 WorldCover-to-Project Class Mapping

| WorldCover Value | WorldCover Class | Project Target Class | Status |
|---:|---|---|---|
| 10 | Tree Cover | Vegetation | Included |
| 20 | Shrubland | Vegetation | Included |
| 30 | Grassland | Vegetation | Included |
| 40 | Cropland | Vegetation | Included |
| 50 | Built-up | Built-up | Included |
| 60 | Bare / Sparse Vegetation | Bare Land | Included |
| 70 | Snow and Ice | Exclude | NoData |
| 80 | Permanent Water Bodies | Water | Included |
| 90–100 | Wetland / Mangroves / Moss | Vegetation | Included; very limited in Tehran |

### 5.2 Metadata Requirements

To ensure reproducibility, record for each dataset:
- Dataset name and filename
- Official data source
- Version or Product Version
- Download date
- Acquisition date
- Spatial extent or tile
- Coordinate Reference System (CRS)
- Native Resolution or Scale
- File format
- License and usage conditions
- Preprocessing operations
- NoData, Cloud Mask, and other quality limitations

Large raw datasets are **not stored in GitHub**. Instead, the README and metadata files record the acquisition method.

### 5.3 OSM for Quality Control and Reference-Sample Refinement

OSM data obtained from **Geofabrik Iran** are used as an auxiliary vector source for quality control and reference-sample refinement. OSM is not considered independent Ground Truth. Important layers: Buildings, Roads, Waterways. Use cases: Built-up sample control, water-feature checking, Mixed-Pixel assessment.

## 6. Stratified Sampling and Visual QA

### 6.1 Separation of Sampling Stages

Reference-data construction and model-training sampling are explicitly separated.

**Official processing order:**

Raw Data
→ Initial Data QC
→ Reference QA / Label QA
→ Candidate Reference Dataset
→ Independent Spatial Test Selection
→ LOCK TEST
→ Development Pool
→ Spatial CV
→ Fold-wise Sampling / Weighting

### 6.2 Reference QA and Test Independence

Once Test is locked, it remains independent of Development Pool, Spatial CV, Hyperparameter Tuning, Model Predictions, etc. No information from these processes may alter Test labels or samples.

### 6.3 Stratified Random Sampling

Sampling is performed using **Stratified Random Sampling** across Water, Vegetation, Built-up, and Bare Land. The sampling unit is a **10 × 10 m Sentinel-2 pixel**. Reference polygons serve only as initial regions.

Initial population consists of valid pixels inside polygons after initial QA/QC (NoData, Missing, Duplicate, Boundary, Mixed Pixels removed). A minimum of **100 valid pixels per class** is a **Data Preparation / Reference QA threshold only**.

After these controls, a **stratified Random QA Audit Sample** is selected using fixed **Seed = 42** with the following sizing rule:

- **Minimum per class:** 50 pixels (for classes with ≥50 valid pixels).
- **Target per class:** the **smaller** of:
  - (a) 10% of the valid population for that class, or
  - (b) 500 pixels.
- **Classes with <50 valid pixels:** all valid pixels are audited.

The audit sample serves as a **process quality indicator**, not a census of the full population. Statistical validity for the QA Acceptance/Rejection Rule (Section 8.1) is achieved with a minimum of 50 pixels per class.

This rule replaces the earlier "10% fixed" specification, which was impractical for populations exceeding millions of pixels and inconsistent with the stated role of the audit sample as a quality indicator (not a full census).

The project must approve a reproducible acceptance/rejection rule for the complete Reference Dataset before Data Preparation.

## 7. Operational Mixed-Pixel Criterion

A pixel is accepted as a **Valid Pure Pixel** only when the entire **10 × 10 m pixel geometry** lies within the target class and does not overlap another class or incompatible feature.

- If a class boundary crosses the pixel, the pixel is Mixed.
- If any portion overlaps another class, it is Mixed.
- Mixed Pixels are excluded from training samples.
- For Built-up samples, pixels overlapping Roads or other classes are Mixed.
- Mere adjacency does not cause exclusion; criterion is geometric overlap **inside the pixel**.
- If OSM Road is centerline only, a valid footprint/width or higher-resolution imagery must be used.
- In QGIS, **Vector Grid** or **Polygonize** may display exact pixel boundaries.

## 8. Visual QA Process

QA samples are inspected in QGIS using:
- Sentinel-2 True Color imagery
- OpenStreetMap layers
- Higher-resolution reference imagery (when available)

The QA Audit Sample is a quality-audit subset; suspicious samples are also inspected.

A sample accepted as **Reference-Confirmed** must satisfy:
- Geometric purity / Pure Pixel condition
- Agreement with actual surface condition
- No confirmed temporal change

Decision states:
| Status | Use |
|--------|-----|
| Confirmed Stable | Eligible as a Reference Sample |
| Confirmed Temporal Change | Removed from training set |
| Unresolved | Remains in QA status; not entered into Training Dataset |

### 8.1 QA Acceptance/Rejection Rule for the Full Reference Dataset

The **Random QA Audit Sample** (Seed = 42, per Section 6.3 sizing rule) is used as a quality indicator, not as an automatic acceptance/rejection criterion for the entire Reference Dataset. The following reproducible rule governs the final acceptance of the Reference Dataset:

**Rule:**

1. For each class, calculate:
   - `Confirmed Stable` rate = (number of Confirmed Stable samples in QA Audit) / (total QA Audit samples for that class)
   - `Confirmed Temporal Change` rate = (number of Confirmed Temporal Change samples in QA Audit) / (total QA Audit samples for that class)
   - `Unresolved` rate = (number of Unresolved samples in QA Audit) / (total QA Audit samples for that class)

2. **Decision thresholds for each class:**

| Condition | Decision |
|-----------|----------|
| `Confirmed Stable rate >= 90%` AND `Unresolved rate <= 5%` | **Accept:** Class Reference Dataset is approved as is. |
| `80% <= Confirmed Stable rate < 90%` OR `5% < Unresolved rate <= 15%` | **Conditional Acceptance:** All Confirmed Temporal Change and Unresolved samples are removed. The remaining population is accepted. The class is documented as having "reduced reference sample count" in the paper. |
| `Confirmed Stable rate < 80%` OR `Unresolved rate > 15%` | **Reject:** The entire class Reference Dataset must be re-evaluated. The QA process must be repeated with expanded polygons or additional higher-resolution reference imagery. If re-evaluation still fails, the class is excluded from the model (following Section 9). |

3. **Overall Reference Dataset Decision:**
   - If all classes are Accepted or Conditionally Accepted → Reference Dataset is **approved** for model training.
   - If any class is Rejected → the Reference Dataset is **not approved**. The Rejected class must be reworked before proceeding.

4. **Documentation:**
   - All QA Audit results, calculated rates, and final decisions must be recorded in `QA_Log.md` with:
     - Per-class `Confirmed Stable`, `Confirmed Temporal Change`, and `Unresolved` rates
     - Final decision per class (Accept / Conditional / Reject)
     - Date of decision
     - Reviewer names

5. **Rationale:**
   - These thresholds are defined as **project-specific operational QA criteria** to ensure a consistent, reproducible, and conservative decision-making process during Reference Dataset preparation.
   - They are **not statistical confidence intervals** for the entire population. The **QA Audit Sample** serves as a **process quality indicator**, not as an inferential statistical estimate of the full Reference Dataset.
   - The 90% stability threshold is chosen to maintain high label purity while accommodating a small margin of WorldCover inaccuracies.
   - The 15% Unresolved cap prevents excessive ambiguity that could degrade model reliability.
   - Conditional acceptance with sample removal maintains data integrity without discarding an entire class unnecessarily.
   - **Important:** The final acceptance decision always requires documented review and approval by the team (recorded in `QA_Log.md`), even if numerical thresholds are met. This ensures human oversight of the QA process.

## 9. Management of Low-Sample Classes

If a class contains fewer than **100 valid pixels after Reference QA**, it is recorded as **Insufficient Valid Reference Samples**.

**Action Plan:**
1. **Option 1:** Expand the sampling area (if spatially feasible) to collect more valid pixels for that class, provided the new samples meet all QA criteria (Pure Pixel, temporal consistency).
2. **Option 2:** If expansion is not possible or still insufficient, the class is **excluded from the final model** and the exclusion is documented in the paper as a limitation.
3. **Artificial samples (oversampling, duplication, augmentation) are never created** to reach the 100-pixel threshold at this stage.
4. Oversampling may only be considered **after the spatial split** and **exclusively within Training Folds** under the approved validation protocol.
5. Validation and Test data are never oversampled or augmented.

## 10. Final Training Candidate Dataset

From confirmed pixels, the project extracts:
- Spectral-band values
- Derived indices
- Other approved Feature Stack values

A final **Class Table** is created for Data Cleaning, EDA, and model training. Final Test samples are not modified during this process.

## 11. Temporal Mismatch: WorldCover vs. Sentinel-2

There is a four-year temporal difference between Sentinel-2 (2025) and WorldCover (2021). WorldCover is a **Label Proxy**, not absolute Ground Truth. Actual temporal changes may exist.

### 11.0 Stage 0 — Baseline Reference Establishment (Independent of Spectral Screening)

To avoid circular dependency, the reference spectral statistics (`NDVI_Reference`, `NDWI_Reference`, `NDBI_Reference`) **must be calculated from an independent subset** that is not subject to the Stage 1 spectral screening.

**Procedure:**

1. From the initial valid population of each class (after initial QA/QC and Mixed-Pixel removal), randomly select a **Baseline Subset** of **at least 50 pixels per class** using fixed `Seed = 42`.

2. This Baseline Subset is **visually inspected and confirmed** in QGIS using:
   - Sentinel-2 True Color imagery
   - High-resolution reference imagery (if available)
   - OSM layers

3. Only pixels confirmed as **visually stable and consistent** with the WorldCover label are retained in the Baseline Subset. If fewer than 30 pixels survive visual confirmation, the baseline must be supplemented with additional manually selected stable pixels.

4. The spectral indices (NDVI, NDWI, NDBI) for this **visually confirmed Baseline Subset** are calculated. The **class-wise mean** of each index from this subset becomes the fixed `NDVI_Reference`, `NDWI_Reference`, and `NDBI_Reference` for the entire project.

5. These reference values are **fixed and immutable** throughout the remaining QA process. They are never recalculated during or after Stage 1, Stage 2, or Stage 3.

**Rationale:**
This approach separates baseline definition from the screening process, eliminating circular logic. The baseline represents the expected spectral behavior of each class based on visually confirmed, stable samples.

### 11.1 Stage 1 — Spectral Mismatch Detection Using Fixed Baseline

For each sample pixel, **NDVI, NDWI, and NDBI** from Sentinel-2 are evaluated against the **fixed reference values** established in Stage 0 (Section 11.0).

A pixel is flagged as **Spectral Suspicion** if at least one condition is exceeded (using the fixed class-wise reference means):
- `|NDVI_S2 - NDVI_Reference| > 0.15` (Unusual vegetation change)
- `|NDWI_S2 - NDWI_Reference| > 0.15` (Unusual moisture/water change)
- `|NDBI_S2 - NDBI_Reference| > 0.15` (Unusual built-surface change)

The **0.15 threshold is an Initial Screening Threshold**, not definitive. It may be reviewed during EDA based on actual index distributions.

### 11.2 Stage 2 — OSM Corroboration

Spectrally suspicious pixels compared with current OSM data.

| OSM Status | Decision | Evidence |
|------------|----------|----------|
| New OSM feature exists within pixel | Preliminary change confirmation | Current OSM provides supporting spatial evidence. Attribution to post-2021 requires Feature History or dated information. |
| No new OSM feature exists | Change not confirmed, but not rejected | Stage 3 required. |

### 11.3 Stage 3 — Final Visual QA

Pixels flagged in Stage 1 reviewed in QGIS using:
- Sentinel-2 True Color imagery
- Higher-resolution reference imagery
- OSM layers

Final decisions use the **Minimum-Two-Evidence Confirmation Rule**. A pixel is classified as **Confirmed Temporal Change** only when at least two of three evidence sources confirm:
1. Spectral mismatch (Stage 1)
2. New OSM feature (Stage 2)
3. Visual confirmation (Stage 3)

| Evidence Combination | Final Decision |
|----------------------|----------------|
| Spectral difference only; OSM and Visual do not confirm | Hold / Unresolved |
| Spectral difference + OSM or Visual confirmation | Actual change accepted; sample removed |
| Spectral difference + OSM + Visual confirmation | Stronger confirmation; sample removed |
| OSM or Visual evidence only, without spectral difference | Hold / Unresolved; requires additional evidence |

### 11.4 QA Log

Record for each sample:
- Pixel or polygon ID
- Original WorldCover class
- Spectral indicators
- Stage 1 result (Yes/No)
- Stage 2 result (Yes/No/Uncertain)
- Stage 3 result (Yes/No)
- Final decision: Retain / Remove / Hold
- Reviewer name, date

### 11.5 Final Temporal-Consistency Decision

- **Confirmed Temporal Change**: Removed from training set.
- **Unresolved**: Removed from Training Candidate Dataset, but record retained in QA_Log.
- Only **Confirmed Stable** samples are eligible for the Reference / Training Candidate Dataset.

### 11.6 Candidate Predictor Status

| Feature | Status |
|---------|--------|
| Elevation | Candidate — excluded from baseline 9-feature stack |
| Slope | Candidate — excluded from baseline 9-feature stack |
| Topographic Texture | Candidate — excluded from baseline 9-feature stack |

None are final predictors before the Ablation Study (T10) and/or Feature Selection.

## 12. Topographic Auxiliary Data: Copernicus DEM GLO-30

Copernicus DEM GLO-30 is used to derive Elevation, Slope, and Topographic Texture as Candidate Model Predictors.

### 12.1 Final DEM/Slope Processing Decision

```
Native Copernicus DEM GLO-30
→ Reproject to EPSG:32639
→ Clip to Study Area + processing buffer
→ Derive Elevation and Slope on native 30 m analysis grid
→ Derive Topographic Texture on same 30 m grid
→ Align each derived raster to Sentinel-2 10 m Final Analysis Grid
```

Terrain derivatives calculated **before** transfer to 10 m grid.

### 12.2 Slope Derivation

Slope derived using GDAL with **degrees**, default `Horn` algorithm, Float32 output:

```bash
gdaldem slope input_dem_utm39n.tif output_slope_30m.tif -of GTiff -co COMPRESS=LZW
```

Actual GDAL version recorded in `metadata.csv`.

### 12.3 Final DEM Grid Alignment

Each raster transferred to exact Sentinel-2 reference grid (CRS, pixel size, origin, extent, boundaries, dimensions). `-tr 10 10` alone insufficient. Resampling:

- Elevation / Slope / Topographic Texture: **Bilinear**
- Categorical layers: **Nearest Neighbor**

### 12.4 Final Topographic Texture Definition

Local standard deviation of elevation in a 3×3 neighbourhood on native 30 m DEM grid:

```
TT_{i,j} = SD(Z_{N_{3 \times 3}})
```

Parameters:

- Input: Copernicus DEM GLO-30
- Derivation grid: Native 30 m DEM
- Window: 3×3 cells (approx. 90 m × 90 m)
- Statistic: Standard deviation of elevation (metres)
- Edge handling: NoData where complete neighbourhood unavailable
- Output type: Float32
- Final grid: Sentinel-2 10 m after derivation
- Status: Candidate Model Predictor

### 12.5 Standardization

- **StandardScaler** is applied only to **SVM** (distance-based).
- Tree-based models (Random Forest, XGBoost) are not sensitive to feature scale.
- Standardization is fitted **only on `X_train`** and then applied to Validation and Test data using the fitted transformation parameters. This prevents Data Leakage.

**Protocol alignment:** The final decision on DEM-derived predictor inclusion is deferred to the Ablation Study (T10), as defined in the Validation Protocol (T03 v1.1). The baseline Feature Stack for validation and modeling is the 9-feature stack defined in T03 v1.1 Section 2.1.

### 12.6 Data Access and CCM

From **28 July 2026**, access to Copernicus DEM may require activation of **CCM (Copernicus Contributing Missions)** in the user profile.

- **Plan A:** Proactive registration and data acquisition through CDSE.
- **Plan B:** If access problems occur, obtain the dataset from a valid public repository such as AWS Open Data Registry.

This preserves the project's Reproducibility requirement.

### 12.7 DEM Metadata

After processing, the following fields are recorded in `metadata.csv`:

```text
dem_source: Copernicus DEM GLO-30
dem_version: GLO-30 (2021)
dem_crs: EPSG:32639
dem_resolution_original: 30m
final_analysis_grid: Sentinel-2 10m
dem_derivation_grid: Native 30m
slope_derivation_stage: Native 30m
dem_resolution_final: 10m (after alignment)
dem_resampling_method: Bilinear
slope_unit: Degree
slope_command: gdaldem slope input_dem.tif output_slope.tif -of GTiff -co COMPRESS=LZW
slope_algorithm: Horn (GDAL default)
gdaldem_version: Actual GDAL version used during execution
```

## 13. Data QA/QC and Data Management Protocol

### 13.1 Preprocessing QA Checklist

| # | QA Item | Acceptance Criterion |
|---:|---|---|
| 1 | CRS | All layers transformed to EPSG:32639 (UTM Zone 39N) |
| 2 | Extent | All datasets cover Tehran Study Area |
| 3 | Final Analysis Grid | All rasters transferred to exact Sentinel-2 10 m grid; Native Resolution and DEM-derivation status recorded |
| 4 | Pixel Grid Alignment | Origin, Extent, Pixel Boundaries exactly match Sentinel-2 Grid Reference; `-tr 10 10` alone insufficient |
| 5 | NoData / Missing Values | Identified and masked |
| 6 | Cloud / Cloud Shadow | Contaminated pixels identified and removed using SCL rules (classes 1, 2, 3, 8, 9, 10, 11) |
| 7 | Geometry Validity | OSM vector features checked for topology |
| 8 | Duplicate / Overlap | Samples removed |
| 9 | Class Distribution | Valid samples per class recorded. 100-pixel threshold applies to Data Preparation / Reference QA only. Oversampling/Weighting only after split and on Training Folds. |
| 10 | Temporal Consistency | Checked via three-stage Spectral, OSM, Visual QA protocol; spectral thresholds are screening thresholds only |
| 11 | Preprocessing Documentation | All operations recorded in `preprocessing_log.txt` |
| 12 | Provenance | Source, version, date, license recorded in `metadata.csv` |
| 13 | Outliers | Values outside physical limits (e.g., NDVI outside `[-1,1]`) or statistical range (mean ± 3 std) flagged initially. Flag only, not automatic removal. Removal requires review and confirmation in `QA_Log`. |
| 14 | Data Type / Format | Compatible with subsequent processing requirements |

## 14. Metadata and Provenance

Minimum fields: `file_name`, `source_url`, `product_version`, `acquisition_date`, `download_date`, `crs`, `native_resolution`, `license`, `preprocessing_notes`.

SHA-256 checksums calculated and stored in `checksums.txt`.

**Study Area Polygon:** `data/raw/study_area/tehran_boundary.gpkg` (must be committed to GitHub or acquisition instructions provided).

### 14.1 T02 Scope Boundary and Handover to Later Tasks

T02 is responsible for data/resource acquisition, dataset selection, provenance, acquisition rules, and operational input specifications.

| Item | T02 Decision | Handover |
|---|---|---|
| Reference QA | WorldCover Label Proxy requires QA/QC | Detailed QA execution belongs to Reference/Label QA task (T05) |
| Sampling | QA Audit Sample with Seed 42 per Section 6.3 | Final model-training sampling belongs after spatial split |
| Spatial Test | Test must be spatially independent and locked before model development | Exact block generation and selection belong to Validation/Spatial-CV task (T03/T09) |
| Spatial CV | Required for primary evaluation | Protocol and implementation belong to Validation/Model Evaluation task (T03/T09) |
| Feature scaling | SVM-only StandardScaler, fit on training data | Implementation belongs to Model Training task (T09) |
| Feature selection/ablation | DEM-derived predictors remain Candidates | Final selection belongs to Feature Selection/Ablation task (T10) |

### 14.2 Spatial Test Selection Handover Criteria

Minimum reproducibility requirements:

1. Test units must be spatial blocks, not independently sampled pixels.
2. Complete candidate-block list generated from documented block grid.
3. Block IDs deterministic and recorded.
4. Final selected Test Block IDs recorded before any model fitting or tuning.
5. Test blocks geographically separated from Development samples per Validation Protocol (T03).
6. Selection seed, block size, separation rule, candidate-block list, final Test Block IDs stored in validation metadata.
7. No model prediction, CV score, or hyperparameter result used to select/modify Test blocks.

Exact block size and separation distance left to Validation Protocol (T03 v1.1 Section 6).

## 15. Anticipated Challenges, Scientific Limitations, and Summary

### 15.1 Main Challenges and Operational Responses

| Challenge | Detailed Explanation | Operational Response |
|---|---|---|
| Temporal mismatch | Four-year gap between WorldCover (2021) and Sentinel-2 (2025) | Apply three-stage spectral/OSM/visual protocol; remove confirmed changes |
| Mixed Pixels | 10 m resolution insufficient for fine urban structures | Identify and remove boundary/Mixed Pixels during Visual QA; use only pure samples |
| Spatial Data Leakage | Spatial correlation leads over-optimistic accuracy | Primary evaluation using Spatial Blocking and Spatial CV (T03 v1.1). Random CV may be used only as optional secondary diagnostic baseline. |

### 15.2 Scientific Limitations

1. Dependence on Auxiliary Label Sources: WorldCover is Proxy; OSM has heterogeneous coverage. Labels cannot be treated as independent Ground Truth.
2. Sentinel-2 Spatial Resolution: 10 m limits identification of very small urban features; Mixed Pixels unavoidable.
3. Temporal Dependence of Results: Results depend on summer 2025; may not generalize to other seasons/years.

### 15.5 T02 Acceptance Criteria

| Acceptance Item | Status |
|---|:---:|
| Dataset decision matrix completed | ✅ |
| Official acquisition sources recorded | ✅ |
| Sentinel-2 July 2025 acquisition window operationalized | ✅ |
| Sentinel-2 `eo:cloud_cover <= 10` filter defined | ✅ |
| Product ID / Tile ID / query metadata recording defined | ✅ |
| SCL masking classes defined explicitly | ✅ |
| Study Area polygon file path specified | ✅ |
| WorldCover explicitly defined as Label Proxy | ✅ |
| DEM/Slope processing order finalized | ✅ |
| Topographic Texture formula, window, scale finalized | ✅ |
| Final 10 m grid alignment rule finalized | ✅ |
| Outlier handling as flag-only with review | ✅ |
| Low-sample class management (exclude or expand) specified | ✅ |
| Spatial Test dependency and reproducibility handover defined | ✅ |
| Sampling / CV / feature-selection scope separated from T02 | ✅ |
| Remaining later-task decisions clearly identified | ✅ |

## 16. Final Summary

The project's datasets are selected from official and freely available sources. For every dataset, source, version, download date, resolution, CRS, license, and preprocessing operations are recorded. Before model development, all data pass through defined QA/QC processes identifying and removing clouds, cloud shadows, NoData pixels, Mixed Pixels, and confirmed temporal inconsistencies. Despite these controls, limitations remain: WorldCover is a Label Proxy, Sentinel-2 has 10 m resolution, and results are temporally dependent. These limitations must be explicitly reported when interpreting results and preparing the paper to preserve scientific transparency and reproducibility.

---

## Change Log T02

### Correction 1 — QA Audit Sample sizing rule operationalized

Replaced the fixed "10% of valid population per class" rule with a stratified sizing rule: minimum 50 pixels per class, target `min(10% of class, 500 pixels)`. Rationale: the 10% rule was impractical for populations exceeding millions of pixels and conflicted with the stated role of the audit sample as a quality indicator, not a census.
