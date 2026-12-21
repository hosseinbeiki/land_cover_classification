# Feature Engineering and Spatial Validation for Urban Land Cover Classification: A Case Study of Tehran Using Sentinel-2 and XGBoost

**Authors:** [To be filled]

**Affiliation:** [To be filled]

**Corresponding Author:** [To be filled]

**Keywords:** Urban land cover classification; Sentinel-2; XGBoost; Spatial cross-validation; Feature ablation; Tehran

---

## Abstract

Accurate urban land cover mapping is essential for sustainable urban management, yet reported classification accuracies in the literature are often inflated by random cross-validation protocols that ignore spatial autocorrelation. This study presents a rigorous, spatially-validated land cover classification framework for Tehran, Iran, using Sentinel-2 Level-2A imagery, Copernicus DEM GLO-30, and ESA WorldCover 2021 v200. We implement a nested spatial cross-validation protocol (5x5 StratifiedGroupKFold) with a locked independent test set, deliberately sacrificing some apparent accuracy to obtain generalizable estimates of model performance.

Starting from a 29-feature baseline, we conduct a systematic ablation study that identifies the Water/Urban indices (MNDWI, AWEI, IBI) as redundant with the base NDWI (removing them changes CV F1 by +0.0023 and Test F1 by -0.0014; adding them back to the final stack changes Test F1 by +0.0008 and CV F1 by -0.0052), while DEM elevation and vegetation texture are shown to be important and the Red Edge bands have a negligible effect on XGBoost. We further demonstrate that adding Slope and a 21x21 Topographic Texture window raises Test Macro F1 from 0.7888 to 0.8039 (+0.0151) and Bare Land F1 from 0.4838 to 0.5210 (+0.0372), an 8% relative gain for the weakest class (CV Macro F1 0.7346 to 0.7512). Design decisions in the final pipeline were taken from cross-validation scores, but the adoption of Slope and Texture departed from the pre-registered rule (Section 5.5), so the test figures should be read as development-stage estimates.

The final XGBoost model, trained on 28 features across 152 development blocks, achieves a Test Macro F1 of 0.8039, Test Accuracy of 0.8491, and Bare Land F1 of 0.5210. Cross-seed stability is confirmed (Test F1 standard deviation = 0.0015 across seeds 42, 123, and 2024). Applied to the full 630.25 km² study area, the model produces a final map with 75.12% built-up, 17.62% vegetation, 6.98% bare land, and 0.27% water, with mean prediction confidence of 87.5% (median 95%). The results demonstrate that careful feature engineering combined with spatial validation can produce both accurate and generalizable urban land cover maps, and highlight the critical importance of reporting validation protocols explicitly in remote sensing studies.

---

## 1. Introduction

### 1.1 Background and Motivation

Urban areas cover a small fraction of the Earth's land surface but host more than half of the global population. Accurate and up-to-date land cover maps of urban areas are therefore essential for a wide range of applications, including urban planning, infrastructure development, environmental monitoring, and climate change adaptation. In rapidly urbanizing regions of the Global South, such as Tehran, Iran, the need for reliable land cover information is particularly acute.

Remote sensing, and in particular Sentinel-2 multispectral imagery, has emerged as the primary data source for urban land cover mapping. With 10 m spatial resolution, 13 spectral bands (including three Red Edge bands and two SWIR bands), and a 5-day revisit frequency, Sentinel-2 provides an unprecedented combination of spatial detail, spectral richness, and temporal frequency (Drusch et al., 2012). Supervised machine learning models, including Random Forest (Breiman, 2001), Support Vector Machines (Cortes & Vapnik, 1995), and gradient boosting methods such as XGBoost (Chen & Guestrin, 2016), have become standard tools for transforming these data into land cover maps.

### 1.2 Problem Statement: Validation Inflation

A critical but often overlooked issue in the land cover classification literature is the choice of validation protocol. The vast majority of published studies use random k-fold cross-validation, which assumes that observations are statistically independent. However, in spatial data, this assumption is routinely violated: nearby pixels are more similar than distant pixels due to spatial autocorrelation (Tobler, 1970). When training and validation sets contain spatially adjacent or even overlapping pixels, the validation accuracy is optimistically biased because the model has effectively seen the validation data during training.

This phenomenon, termed "spatial leakage" (Roberts et al., 2017; Ploton et al., 2020), can substantially inflate reported accuracy, with the size of the effect depending on the strength of spatial autocorrelation in the data and on how training and validation samples are arranged in space. The problem is particularly severe in urban environments, where land cover is highly clustered and spatial autocorrelation is strong. Consequently, accuracies reported under random cross-validation may not generalize to unseen spatial locations.

Several recent studies have addressed this issue. Roberts et al. (2017) proposed spatial cross-validation using geographic blocks, showing that it produces more realistic estimates of model performance. Ploton et al. (2020) showed, for large-scale mapping of tropical forest aboveground biomass, that spatial validation can reveal poor predictive performance that random cross-validation hides. Milà et al. (2022) proposed nearest-neighbour distance matching leave-one-out cross-validation for map validation and showed that the suitability of random and spatial CV depends on the prediction area, the sampling pattern and the landscape autocorrelation. Despite these methodological advances, spatial CV remains underutilized in urban land cover studies.

### 1.3 Study Objectives

This study has three overarching objectives:

1. **To develop a rigorous, spatially-validated land cover classification framework** for Tehran, Iran, using Sentinel-2 imagery and XGBoost, with an explicit nested spatial cross-validation protocol and a locked independent test set.

2. **To identify the optimal feature stack** through a systematic ablation study, testing the individual contributions of spectral bands, indices, DEM derivatives, texture features, and Red Edge bands, and thereby determining which features are essential, which are redundant, and which have interaction effects that only manifest under specific conditions.

3. **To demonstrate the practical utility of the framework** by producing a full study area classification map and quantifying the spatial distribution of land cover classes across Tehran.

### 1.4 Novel Contributions

The main novel contributions of this work are:

- **A reproducible, multi-phase ablation framework** that separates feature selection from hyperparameter tuning and from sample-size scaling, allowing the individual contributions of each design choice to be isolated.

- **A negative result on Slope:** removing Slope from the final stack changes CV F1 by -0.0022 (1000 m) and -0.0036 (2000 m) and Test F1 by +0.0010 (1000 m) and +0.0012 (2000 m). Slope therefore has no measurable marginal contribution at either block size, and a Slope x Block Size interaction is not supported.

- **An honest, transparency-focused reporting of validation protocol**, including documentation of the assumptions, deviations, and limitations, providing a template for future studies.

- **A demonstration of the redundancy of Water/Urban indices** (MNDWI, AWEI, IBI) in the presence of base NDWI, confirmed independently at two block sizes and at two feature stack sizes.

### 1.5 Paper Organization

The remainder of this paper is organized as follows. Section 2 reviews related work. Section 3 describes the study area and data. Section 4 details the methodology, including the spatial validation protocol and ablation design. Section 5 presents the results of each ablation phase. Section 6 discusses the findings in the context of the literature, addresses limitations, and outlines future directions. Section 7 concludes the paper.

---

## 2. Related Work

### 2.1 Urban Land Cover Classification with Sentinel-2

Sentinel-2 has been widely used for land cover and land use mapping since the first satellite was launched in 2015. Phiri et al. (2020) reviewed the literature and concluded that Sentinel-2 has a positive impact on mapping crops, forests, urban areas and water resources, which they attribute to its 10 m resolution, five-day revisit and red-edge bands; they also report that integrating Sentinel-2 with other data improves overall accuracy. A recent systematic review of 89 studies (Jocea et al., 2025) contrasts accuracies above 98% on benchmark datasets with the 75% to 85% typically reached by regional and global operational systems, a gap of 18.5 percentage points, and names the inflation of reported accuracy by spatial autocorrelation among the causes.

Several studies compare classifiers on Sentinel-2 data (Table R1). Thanh Noi & Kappas (2018) compared RF, kNN and an RBF SVM on a 30 × 30 km area of northern Vietnam with six classes and 14 training-set sizes; SVM gave the highest overall accuracy (up to 95.32%), followed by RF (94.70%) and kNN (94.59%), and accuracy levelled off above about 750 training pixels per class. Abdi (2020) compared SVM, RF, XGBoost and a deep neural network in a boreal Swedish landscape with eight classes and found SVM best (overall accuracy 0.758 ± 0.017), followed by XGBoost (0.751 ± 0.017), RF (0.739 ± 0.018) and the neural network (0.733). Dabija et al. (2021) compared classifiers on Sentinel-2 and Landsat 8 images for three European areas and also found SVM with a radial kernel to be the most accurate, followed by RF. In most of these studies the reference data were split at random, either between samples or, as in Thanh Noi & Kappas (2018), between training polygons and separate test points at least 15 m away. Zhang et al. (2021) report an overall accuracy of 98.3% for a Bayesian-optimised RF on a single 636 × 954 pixel scene of Beijing, obtained from a random 80/20 split of pixels labelled inside polygons; pixels of the same polygon can fall on both sides of such a split. These accuracies are therefore not comparable with estimates from spatially independent validation.

**Table R1. Selected Sentinel-2 land cover studies and how their accuracy was validated** (figures as reported by the authors)

| Study | Data and area | Classes | Methods | Reported result | Validation of the reported accuracy |
|-------|---------------|---------|---------|-----------------|-------------------------------------|
| Thanh Noi & Kappas (2018) | Sentinel-2A, 30 × 30 km, northern Vietnam | 6 | RF, kNN, SVM | OA up to 95.32% (SVM), 94.70% (RF), 94.59% (kNN) | Independent test points, buffered 15 m from training polygons; no spatial CV |
| Abdi (2020) | Sentinel-2 (four seasons), boreal Sweden | 8 | SVM, RF, XGBoost, DNN | OA 0.758 (SVM), 0.751 (XGBoost), 0.739 (RF), 0.733 (DNN) | Random stratified 70/30 split; random repeated k-fold CV for tuning |
| Zhang et al. (2021) | Sentinel-2B, 636 × 954 pixels, Beijing | 5 | SVM, RF, Bayesian-optimised RF | OA 0.9322, 0.9650, 0.9834 | Random 80/20 split of labelled pixels |
| Zandler et al. (2022) | Sentinel-2, SRTM; Wakhan, Afghanistan | 9 | RF | OA 0.81 (2016), 0.80 (2018) | 100-times repeated spatial 10-fold CV (k-means); OA 0.91 and 0.92 without spatial CV |
| Ludwig et al. (2022) | Sentinel-2 composite, North Rhine-Westphalia, Germany | 6 | RF with 12 or 5 selected predictors | Spatial CV 0.84 and 0.83; independent regions 0.71 and 0.77 | Leave-polygon-out CV (20 folds) and independent test regions |
| Ramezan et al. (2019) | NAIP and LiDAR, 2,609 km², West Virginia | 4 | Object-based SVM | OA 89.1% to 97.9% depending on the sample design | Independent random validation sample of 10,000 objects |
| Shandu et al. (2026) | Sentinel-2 with auxiliary variables, two South African metropolitan areas | n/a | RF | OA 83.63% to 89.47% and 82.29% to 88.57% when auxiliary features are added | Block cross-validation and random hold-out |
| Li et al. (2022) | Sentinel-2 time series, Indian Himalayan Region | cropland map | RF, SVM | About 87% average accuracy | Spatial k-fold CV and held-out districts |

Where validation is spatial, the reported accuracies are lower and the gap to random validation can be measured. Zandler et al. (2022) obtained overall accuracies of 0.80 to 0.81 with repeated spatial cross-validation and 0.91 to 0.92 without it, an optimistic bias of about ten percentage points. Ludwig et al. (2022) found that a spatial cross-validation accuracy of 0.83 to 0.84 overstated the accuracy of 0.71 to 0.77 reached on independent regions, and that a reduced predictor set transferred better. Ramezan et al. (2019) showed that sample design matters even with an independent validation set: deliberately selected samples had very high spatial autocorrelation (Moran's I 0.69 to 0.99) and gave the lowest accuracies (89.1% to 90.5%).

Our study uses nested spatial cross-validation with a spatially independent test set, and extends it with a multi-phase ablation design and a detailed analysis of feature contributions.

### 2.2 Feature Engineering for Land Cover Classification

Feature engineering is critical for land cover classification. Standard approaches include:

- **Spectral indices** such as NDVI (Tucker, 1979), NDWI (McFeeters, 1996), NDBI (Zha et al., 2003), and MNDWI (Xu, 2006). These indices exploit the contrast between spectral bands to enhance specific land cover types.

- **Red Edge bands** (B5, B6, B7, B8A) are unique to Sentinel-2 and have been shown to improve vegetation classification (Frampton et al., 2013). In a boreal land cover study, red-edge and SWIR bands made up nearly half of the twenty most important Sentinel-2 bands (Abdi, 2020), and in cold grasslands the SWIR band 12 and soil-adjusted indices were among the most important predictors (Zandler et al., 2022). Our urban results differ: removing the red-edge bands had a negligible effect on XGBoost (Section 5.3).

- **Texture features** capture spatial patterns and have been used extensively in urban classification (Ouma et al., 2008). Common approaches include local standard deviation, entropy, and Grey-Level Co-occurrence Matrix (GLCM) features.

- **DEM derivatives** such as elevation, slope, and aspect provide terrain context and can help distinguish between classes that would otherwise be spectrally similar (e.g., bare land on hillslopes vs. flat built-up areas). Shandu et al. (2026) report that adding auxiliary features to Sentinel-2 bands and indices raised the overall accuracy of an RF classifier from 83.63% to 89.47% and from 82.29% to 88.57% in two South African metropolitan areas, although the confidence intervals of the two scenarios overlap.

However, the individual contribution of each feature group is rarely quantified. Most studies simply include a large set of features and report overall accuracy, without testing the marginal benefit of each addition. This leaves open the question of which features are essential and which are redundant. Our ablation study directly addresses this gap.

### 2.3 Model Selection: RF, SVM, XGBoost

Random Forest, SVM, and XGBoost are the most commonly used models for land cover classification. Random Forest is robust to overfitting and handles high-dimensional data well, but can be sensitive to class imbalance. SVM with an RBF kernel performs well on small datasets but has O(n^2) training complexity that limits scalability. XGBoost is a gradient boosting method that often achieves state-of-the-art performance on tabular data and handles class imbalance through scale_pos_weight or sample weights.

XGBoost (Chen & Guestrin, 2016) is a widely used gradient boosting implementation for tabular data. In our experiments it outperformed RF and SVM (Section 5.1), and the SVM showed a performance ceiling even with 2.5x more training samples (Section 5.2), so the difference is not a matter of sample size. This ordering differs from Abdi (2020), where SVM was marginally more accurate than XGBoost (0.758 against 0.751, with standard deviations of 0.017 for both), and the SVM comparison here depends on how the features are scaled (Section 4.6); model rankings therefore appear to depend on the data and on the validation design.

### 2.4 Spatially Explicit Validation

The importance of spatially explicit validation for remote sensing has been recognized at least since Roberts et al. (2017). Meyer & Pebesma (2021) introduced the area of applicability of spatial prediction models, Ploton et al. (2020) showed that spatial validation can reveal poor performance hidden by random validation, and Milà et al. (2022) proposed a prediction-oriented cross-validation for map validation. For land cover mapping with Sentinel-2, Zandler et al. (2022) and Ludwig et al. (2022) quantified how much random validation overstates accuracy (see Table R1 and the discussion there).

The most common approach is to divide the study area into spatial blocks of fixed size and use block-grouped cross-validation (StratifiedGroupKFold in scikit-learn). The block size is typically chosen based on the variogram range, or as a fraction of the study area. In this study, we followed T03 protocol (the project's internal validation protocol document), which specifies a variogram-based approach with a documented fallback. The variogram fitting produced a pure nugget effect (indicating no detectable spatial autocorrelation at scales larger than the pixel), so a fallback block size of 2000 m was used, verified through sensitivity analysis.

---

## 3. Study Area and Data

### 3.1 Study Area: Tehran, Iran

Tehran (35.69° N, 51.39° E) is the capital of Iran and one of the largest cities in the Middle East, with a population of approximately 9.5 million (Tehran municipality) and an urban area of about 630 km². The city lies at the southern foothills of the Alborz Mountains, with elevations ranging from approximately 1,100 m in the south to over 1,800 m in the north. This elevation gradient creates significant environmental variation within the city, from arid southern districts to green northern hillsides.

The study area was delineated using the official Tehran boundary vector polygon (`tehran_boundary.gpkg`), which covers 630.25 km². Four land cover classes were targeted: Water, Vegetation, Built-up, and Bare Land. These classes represent a standard taxonomy for urban land cover classification.

### 3.2 Sentinel-2 Imagery

The primary data source is Sentinel-2 Level-2A imagery from the Copernicus Data Space Ecosystem (CDSE). A single summer 2025 scene (acquired 2025-07-02, tile 39SWV) was selected based on the following criteria:

- Cloud cover <= 10% (metadata)

- Temporal priority: July 2025

- Spatial intersection with the study area

The scene belongs to processing baseline N05.11, whose L2A bands are stored as DN = reflectance x 10,000 + 1,000. The offset (BOA_ADD_OFFSET = -1000, read from the product metadata) was subtracted from every spectral band before any index was computed, and values were clipped at a minimum DN of 1. Water-mask thresholds are expressed on the corrected values (B11 < 1500, B2 < 800, NDWI > 0).

After SCL (Scene Classification Layer) masking (masking classes 1, 2, 3, 8, 9, 10, 11 for clouds, shadows, and defects), the usable imagery provides 29 spectral bands and indices.

### 3.3 Reference Data: ESA WorldCover 2021 v200

Training labels were obtained from ESA WorldCover 2021 v200 (10 m resolution), which is a global land cover product. WorldCover (Zanaga et al., 2022) was used as a *label proxy* rather than independent ground truth; the product is itself derived from Sentinel-1 and Sentinel-2 data. The WorldCover-to-Project class mapping was:

- Tree Cover, Shrubland, Grassland, Cropland → Vegetation

- Built-up → Built-up

- Bare/Sparse Vegetation → Bare Land

- Permanent Water Bodies → Water

- Snow/Ice, Wetland, Mangroves → excluded

A comprehensive QA/QC procedure was applied, including:

- **Spectral mismatch detection** using NDVI, NDWI, and NDBI thresholds

- **OSM corroboration** for suspicious pixels

- **Visual QA** in QGIS for 10% random sample (seed=42)

The final reference dataset contained 5.36 million valid samples across the four classes.

### 3.4 DEM and OSM

Copernicus DEM GLO-30 (30 m resolution) was used to derive terrain features (Elevation, Slope, Topographic Texture). OpenStreetMap (OSM) data from Geofabrik Iran were used for quality control (feature matching, water body verification, mixed-pixel assessment).

---

## 4. Methodology

### 4.1 Feature Engineering

We constructed a feature stack starting from a 29-feature baseline, then conducted a systematic ablation study to determine the optimal configuration. The final 28-feature stack (see Table 1) comprises:

**Table 1. Final 28-Feature Stack (F28_Tex21)**

| Group | Features | Count |
|-------|----------|-------|
| G1: Base spectral bands | B2, B3, B4, B8, B11, B12 | 6 |
| G2: Base indices | NDVI, NDWI, NDBI | 3 |
| G3: Water mask | Water_Mask | 1 |
| G4: Specialized indices | BAEI, DBSI, BSI, MNDBaI, NDBI_NDVI_ratio | 5 |
| G5: DEM | DEM_elevation | 1 |
| G6: Red Edge bands | B5, B6, B7, B8A | 4 |
| G7: Advanced vegetation | EVI, MSAVI, NDRE | 3 |
| G9: Vegetation texture | NDVI_std, B11_std, B8A_std | 3 |
| G10: Slope | Slope | 1 |
| G11: Topographic texture | Topo_Tex_21 | 1 |
| **Total** | | **28** |

All features were computed on a common 10 m grid aligned with the Sentinel-2 reference raster. Slope was derived from the DEM using Horn's algorithm, and Topographic Texture was computed as the 21x21 local standard deviation of elevation (corresponding to a 210 m x 210 m footprint).

### 4.2 Spatial Block Design

The study area was divided into a regular grid of 2000 m x 2000 m spatial blocks, yielding 202 blocks with valid data. The block size was selected based on the following criteria:

1. **Variogram analysis**: Variogram fitting on NDVI residuals produced a pure nugget effect (range = 54,890 m, effectively hitting the upper bound), indicating no detectable spatial autocorrelation at scales larger than the pixel. Two estimators (Matheron and Cressie-Hawkins) produced consistent results, confirming the finding.

2. **Fallback rule**: When variogram fitting fails, the protocol specifies a fallback block size of 1500 m. The smallest candidate >= 1500 m is 2000 m.

3. **Sensitivity analysis**: Block sizes 1000, 2000, 3000, and 5000 m were tested (Section 5.2). 2000 m produced the best Test F1 with the final feature stack.

The Independent Test was selected using a deterministic greedy fill rule: starting from the smallest block ID and adding blocks until the 20% area target was reached (with 1% overshoot tolerance). This produced 40 test blocks (160 km², 19.80% of the study area). Blocks directly adjacent to test blocks (10 blocks) were excluded from the Development Pool as a buffer zone, leaving 152 development blocks.

### 4.3 Nested Spatial Cross-Validation

We used **Nested StratifiedGroupKFold** with 5 outer folds and 5 inner folds, grouped by `spatial_block_id` and stratified by land cover class. The nested design ensures that:

- **Outer CV** estimates performance across spatial blocks (see Section 6.3 for the remaining optimism sources).

- **Inner CV** is used for hyperparameter tuning, fitted only on the outer training folds.

- **No spatial block** appears in both training and validation portions of any fold. In the code released with this paper, training samples within 500 m of an outer validation block are additionally dropped (`spatial_cv.cv_buffer_m`), in the spirit of the buffer already used between the development pool and the independent test set. The numbers reported here were produced before this buffer was added to the CV folds; re-running the pipeline will change the CV figures slightly.

The structural minimum of 7 development blocks (per T03 v1.2) was satisfied (152 blocks available). Every outer and inner validation fold contained at least one sample from each of the four classes.

### 4.4 Ablation Study Design

The ablation study was organized into six independent phases (Table 2):

**Table 2. Ablation Study Phases**

| Phase | Purpose | Method |
|-------|---------|--------|
| 1 | Hyperparameter tuning | Expanded GridSearchCV across RF, SVM, XGBoost |
| 2 | SVM sample size | 20k, 35k, 50k samples |
| 3 | Feature ablation (H1-H5) | 6 feature sets compared |
| 4 | Block size sensitivity | 1000, 2000, 3000, 5000 m |
| 5 | Slope + Texture additions | Set_E, +Slope, +Tex, +Both |
| 6 | Multi-scale texture | 9x9, 15x15, 21x21, multi-scale |
| 6B | Full stack comparison | F28_Tex21 vs F31_Full |
| 7 | Seed sensitivity | 3 seeds (42, 123, 2024) |

Each phase used the identical spatial CV protocol, sampling strategy, and random seed, ensuring comparability.

### 4.5 Sampling Strategy

Training folds were subsampled using per-class caps to manage class imbalance and computational cost:

| Class | Cap |
|-------|-----|
| Water | 5,000 |
| Bare_land | 15,000 |
| Vegetation | 30,000 |
| Built_up | 50,000 |
| **Total** | **100,000** |

Sampling was applied only to the training portion of each fold. Validation folds and Independent Test were never subsampled. This is a standard practice for large-scale classification (Maxwell et al., 2018).

### 4.6 Model Selection

The final model is XGBoost, selected based on Phase 1-7 results. Hyperparameters:

- `max_depth=4`

- `learning_rate=0.1`

- `n_estimators=200`

- `subsample=0.8`

- `colsample_bytree=0.8`

- `random_state=42`

The SVM comparison model clips every feature to its training 0.5 to 99.5 percentiles before standardisation, because the heavy-tailed ratio indices of dark pixels (water) otherwise make the RBF kernel miss the water class after the radiometric correction (water F1 0.27 vs 0.99 in a diagnostic run).

Class imbalance for XGBoost was handled through the per-class sampling caps of Section 4.5 (no class or sample weights were used); `class_weight="balanced"` was applied only to Random Forest and SVM. Because the caps change the class prior seen in training, predicted probabilities are not calibrated to the true class frequencies.

---

## 5. Results

### 5.1 Phase 1: Hyperparameter Tuning

Expanded search spaces (24 combinations for RF, 8 for SVM, 12 for XGBoost) produced no meaningful improvement over the T09 baseline (Table 3). Final hyperparameters were selected from inner-CV scores only.

**Table 3. Phase 1 Results (Phase 1 vs T09 Baseline)**

| Model | T09 CV F1 | T10 CV F1 | Delta | T09 Test F1 | T10 Test F1 | Delta |
|-------|-----------|-----------|-------|-------------|-------------|-------|
| RandomForest | 0.7258 | 0.7127 | -0.0131 | 0.7792 | 0.7848 | +0.0056 |
| XGBoost | 0.7302 | 0.7425 | +0.0123 | 0.7877 | 0.7911 | +0.0034 |
| SVM | 0.6378 | 0.6383 | +0.0005 | 0.7440 | 0.7440 | 0.0000 |

All CV deltas are within the across-fold standard deviation (0.03 to 0.09). For XGBoost, the final model was refit with early stopping on a random 15% holdout of the training rows (best iteration 631); because that holdout is not block-based, it is spatially autocorrelated with the training rows and the stopping point is slightly optimistic. The SVM pipeline clips every feature to its training 0.5 to 99.5 percentiles before standardisation (Section 4.6). This finding supports the principle that **hyperparameter tuning has diminishing returns when features are informative** (Breiman, 2001).

### 5.2 Phase 2: SVM Sample Size Study

SVM performance was evaluated at 20k, 35k, and 50k samples (Table 4):

**Table 4. SVM Sample Size Study**

| Sample Size | CV F1 | Test F1 | Test Accuracy |
|-------------|-------|---------|---------------|
| 20,000 | 0.6138 | 0.7427 | 0.7480 |
| 35,000 | 0.6285 | 0.7511 | 0.7569 |
| 50,000 | 0.6317 | 0.7461 | 0.7430 |
| Delta (20k to 50k) | +0.0179 | +0.0034 | -0.0050 |

SVM exhibits a **performance ceiling** at approximately Test F1 = 0.75. Increasing training samples 2.5x improved CV F1 by 0.018 but not Test F1. This suggests that the SVM's limitation for this dataset is largely model-intrinsic rather than sample-size-dependent, and XGBoost's advantage (0.8039 vs about 0.745 Test F1) is therefore structural, supporting the T09 comparison despite different sample sizes.

### 5.3 Phase 3: Feature Ablation (H1-H5)

Six feature sets were compared at the 2000 m block size (Table 5):

**Table 5. Feature Ablation Results**

| Set | #Feat | CV F1 | Test F1 | Bare F1 |
|-----|-------|-------|---------|---------|
| A_Full | 29 | 0.7322 | 0.7902 | 0.4898 |
| B_No_DEM | 28 | 0.7237 | 0.7730 | 0.4659 |
| C_No_Texture | 26 | 0.7107 | 0.7349 | 0.3369 |
| D_No_RedEdge | 25 | 0.7336 | 0.7881 | 0.4808 |
| **E_No_WaterUrban** | **26** | **0.7346** | **0.7888** | **0.4838** |
| F_Top10 | 10 | 0.7114 | 0.7670 | 0.4674 |

**Key findings:**

- **H1 (DEM redundant):** REJECTED. Removing DEM_elevation drops Test F1 by -0.0172 (CV -0.0085). Contrary to the T09 importance analysis, DEM_elevation has non-trivial interaction effects.

- **H2 (Texture critical):** REVISED. The aggregate CV delta (-0.0215) was below the initial 0.03 threshold, but Test F1 fell by 0.0553 and **Bare_land F1 dropped from 0.49 to 0.34** (-0.15) when texture features were removed. Texture is essential for bare land specifically, and its contribution is partly masked by class imbalance in the aggregate metric.

- **H3 (Red Edge):** Negligible for XGBoost (CV +0.0014, Test -0.0021 when removed).

- **H4 (Water/Urban indices redundant):** ACCEPTED. Removing MNDWI, AWEI, IBI changes CV F1 by +0.0023 and Test F1 by -0.0014.

- **H5 (Top 10 comparable):** REJECTED. Top 10 features lose 0.0209 CV F1 and 0.0232 Test F1.

**Decision:** Feature stack reduced from 29 to 26 features (Set_E).

### 5.4 Phase 4: Block Size Sensitivity

Block size sensitivity was evaluated in two phases. First at 26 features (Table 6a):

**Table 6a. Block Size Sensitivity (26 features)**

| Block Size | CV F1 | Test F1 | Test Blocks | Dev Blocks | Test minus CV |
|------------|-------|---------|-------------|------------|---------------|
| 1000 m | 0.7686 | 0.7834 | 145 | 558 | +0.0148 |
| **2000 m** | 0.7346 | **0.7888** | 40 | 152 | +0.0542 |
| 3000 m | 0.7582 | 0.7858 | 19 | 71 | +0.0276 |
| 5000 m | 0.7043* | 0.7762 | 8 | 29 | +0.0719 |

*5000 m: one fold skipped due to a class coverage violation (4 folds).

After the full feature engineering, the 1000 m configuration was re-evaluated with 28 features (Table 6b):

**Table 6b. 1000 m vs 2000 m (F28_Tex21)**

| Metric | 1000 m | 2000 m | Delta |
|--------|--------|--------|-------|
| CV F1 | 0.7763 | 0.7512 | +0.0251 |
| Test F1 | 0.7932 | **0.8039** | -0.0107 |
| Test Acc | 0.8443 | **0.8491** | -0.0048 |
| Bare F1 | 0.4832 | **0.5210** | -0.0378 |
| Test Blocks | 145 | 40 | n/a |
| Dev Blocks | 558 | 152 | n/a |

The two configurations use different test blocks, so the test deltas are indicative only.

**Decision:** 2000 m retained. The 1000 m configuration's higher CV F1 (0.7763 vs 0.7512) does not translate to higher Test F1, which is consistent with residual spatial autocorrelation between small blocks inflating CV.

**Slope ablation at both block sizes.** Removing Slope from the final 28-feature stack gives (Table 6c):

**Table 6c. Contribution of Slope (F28_Tex21 vs the same stack without Slope)**

| Block size | CV F1 with / without | Test F1 with / without | Bare F1 with / without |
|------------|----------------------|------------------------|------------------------|
| 1000 m | 0.7763 / 0.7741 | 0.7932 / 0.7942 | 0.4832 / 0.4857 |
| 2000 m | 0.7512 / 0.7476 | 0.8039 / 0.8051 | 0.5210 / 0.5197 |

At both block sizes the CV contribution of Slope is small and positive (+0.0022 and +0.0036, well inside the fold-to-fold standard deviation of about 0.03) and the Test contribution is slightly negative (-0.0010 and -0.0012). The Slope x Block Size interaction suggested by an earlier analysis is **not supported**. Slope is retained in the final stack because it was part of the configuration evaluated throughout, but the evidence does not show that it helps; the gain from adding Slope and Texture in Section 5.5 is attributable mainly to the Texture feature (Set_E + Tex: CV 0.7434, Test 0.7983 vs Set_E + Slope: CV 0.7374, Test 0.7926).

### 5.5 Phase 5: Slope and Topographic Texture

Adding Slope and Topographic Texture to Set_E improved performance across all metrics (Table 7):

**Table 7. Slope + Texture Additions**

| Set | #Feat | CV F1 | Test F1 | Bare F1 |
|-----|-------|-------|---------|---------|
| Set_E | 26 | 0.7346 | 0.7888 | 0.4838 |
| +Slope | 27 | 0.7374 | 0.7926 | 0.4949 |
| +Tex (9x9) | 27 | 0.7434 | 0.7983 | 0.5057 |
| **+Both** | **28** | 0.7469 | **0.7980** | **0.5062** |

Adding both features improved CV F1 in all five outer folds (per-fold differences +0.0090, +0.0118, +0.0260, +0.0112, +0.0034; mean +0.0123). A paired t-test on these five fold scores gives t = 3.29, p = 0.030 (df = 4). The Bare_land F1 improvement (+0.0224) crossed the 0.50 threshold for the first time.

**Decision:** Both features were adopted, which is a **deviation from the pre-registered rule** (adopt only if ΔCV > 0.02 or ΔBare_land > 0.05; observed ΔCV = +0.0123 and ΔBare_land = +0.0224, so the rule would have rejected them). The adoption rests on the consistent direction of the fold differences and a post-hoc paired t-test. The folds are spatially autocorrelated and share the same development pool, so the test is exploratory and its p-value should not be read at face value. In the released code the rule is evaluated on CV only.

### 5.6 Phase 6: Multi-Scale Texture

Different window sizes for Topographic Texture were tested (Table 8):

**Table 8. Multi-Scale Texture Comparison**

| Set | #Feat | CV F1 | Test F1 | Bare F1 | Bare Precision |
|-----|-------|-------|---------|---------|----------------|
| F28_Tex9 | 28 | 0.7469 | 0.7980 | 0.5062 | 0.4139 |
| F28_Tex15 | 28 | 0.7479 | 0.8001 | 0.5091 | 0.4284 |
| **F28_Tex21** | **28** | **0.7512** | **0.8039** | **0.5210** | **0.4464** |
| F30_Multi | 30 | 0.7463 | 0.8037 | 0.5185 | 0.4441 |

The 21x21 window (210 m footprint) has the highest CV F1 and outperforms 9x9 (90 m) and 15x15 (150 m) on all reported metrics, although the differences between windows are small relative to the fold-to-fold standard deviation (about 0.03). The multi-scale configuration (F30) was no better than the 21x21 alone (CV 0.7463 vs 0.7512), indicating that the smaller windows add redundancy rather than information.

**Decision (by CV F1):** Replace Topo_Tex_9 with Topo_Tex_21. Feature count remains 28.

### 5.7 Phase 6B: Full Stack Comparison

The final feature stack (F28_Tex21) was compared to the full 31-feature stack (F31_Full, adding back MNDWI, AWEI, IBI). Results (Table 9):

**Table 9. Full Stack Comparison**

| Metric | F28_Tex21 | F31_Full | Delta |
|--------|-----------|----------|-------|
| #Features | 28 | 31 | +3 |
| CV F1 | 0.7512 | 0.7460 | -0.0052 |
| Test F1 | 0.8039 | 0.8047 | +0.0008 |
| Test Acc | 0.8491 | 0.8495 | +0.0004 |
| Bare F1 | 0.5210 | 0.5209 | -0.0001 |
| Water F1 | 0.9903 | 0.9923 | +0.0019 |

The +0.0008 Test F1 delta is well within noise and CV F1 is lower for the 31-feature stack. **The Water/Urban indices remain redundant even with the new features.** The 28-feature stack is retained.

### 5.8 Phase 7: Seed Sensitivity

The final model was evaluated across three random seeds (Table 10):

**Table 10. Seed Sensitivity**

| Seed | CV F1 | Test F1 | Test Acc | Bare F1 |
|------|-------|---------|----------|---------|
| 42 | 0.7512 | 0.8039 | 0.8491 | 0.5210 |
| 123 | 0.7581 | 0.8023 | 0.8478 | 0.5169 |
| 2024 | 0.7630 | 0.8059 | 0.8522 | 0.5219 |
| **Mean ± Std** | **0.7575 ± 0.0048** | **0.8040 ± 0.0015** | **0.8497 ± 0.0018** | **0.5199 ± 0.0022** |

Test F1 standard deviation across seeds is 0.0015 (0.18% of the mean). A one-way ANOVA on CV fold scores showed no significant difference between seeds (F = 0.11, p = 0.90). **The model is stable.** The seeds change the fold assignment and the sampling, not the independent test set.

### 5.9 Final Model Performance

The final XGBoost model (28 features, seed=42) achieves the following metrics on the locked Independent Test set (877,846 samples, 40 blocks):

**Overall metrics:**

- Test Macro F1: **0.8039** (block-bootstrap 95% CI 0.687 to 0.824)

- Test Accuracy: **0.8491** (95% CI 0.829 to 0.867)

- Macro precision 0.8046, macro recall 0.8143

**Per-class metrics (Table 11):**

**Table 11. Per-Class Performance on Independent Test**

| Class | Precision | Recall | F1 | F1, 95% CI | Support |
|-------|-----------|--------|-----|------------|---------|
| Water | 0.9861 | 0.9946 | **0.9903** | 0.530 to 0.996 | 12,043 |
| Vegetation | 0.8685 | 0.7169 | 0.7854 | 0.707 to 0.833 | 195,004 |
| Built_up | 0.9176 | 0.9202 | 0.9189 | 0.902 to 0.932 | 590,456 |
| Bare_land | 0.4464 | 0.6256 | **0.5210** | 0.407 to 0.605 | 80,343 |

Confidence intervals are percentile intervals from 2,000 block-bootstrap resamples of the 40 test blocks. The very wide lower bound for water arises because water occurs in only a few test blocks, so many resamples contain little or no water. The confusion matrix (rows = true class; columns = water, vegetation, built_up, bare_land) is: water 11,978 / 0 / 62 / 3; vegetation 18 / 139,791 / 24,309 / 30,886; built_up 143 / 15,532 / 543,341 / 31,440; bare_land 8 / 5,641 / 24,431 / 50,263. Of the 80,343 bare-land test pixels, 24,431 are labelled built_up and 5,641 vegetation; of the 195,004 vegetation pixels, 30,886 are labelled bare_land and 24,309 built_up.

Water is classified near-perfectly (F1 = 0.990). Built_up achieves 0.919, reflecting its dominance in the training data. Vegetation achieves 0.785. Bare_land remains the weakest class (F1 = 0.521), primarily due to low precision (0.4464), indicating that the model over-predicts bare land in areas that are actually built_up or mixed.

### 5.10 Full Study Area Prediction

The final model (corrected radiometry, 28 features, seed 42) was applied to the entire 630.25 km² study area (6,302,500 valid pixels) using the rebuilt feature rasters, with the study-area mask applied (Table 12).

**Table 12. Final Land Cover Classification**

| Class | Pixels | Area (km²) | Share |
|-------|--------|------------|-------|
| Water | 17,209 | 1.72 | 0.27% |
| Vegetation | 1,110,798 | 111.08 | 17.62% |
| Built_up | 4,734,530 | 473.45 | 75.12% |
| Bare_land | 439,963 | 44.00 | 6.98% |

Prediction confidence (the model's highest class probability) has mean 87.5%, median 95%, 5th percentile 54% and 95th percentile 99%. These shares are pixel counts of the predicted map; they are not corrected for classification error (Section 6.3). Because the training caps change the class prior, the probabilities are not calibrated to true class frequencies, and the mean includes pixels that were used for training.

For reference, the development pool contains 86.7% built_up samples and the independent test set 67.3%.

---

## 6. Discussion

### 6.1 Key Findings

The results of this study support four main conclusions.

**First, feature engineering is the dominant lever for improving classification accuracy.** Phases 1 and 2 showed that hyperparameter tuning and sample size scaling produced negligible gains, while Phases 5 and 6 (adding Slope and Topographic Texture) produced the largest improvements of the study (+0.0108 Test F1, +0.0351 Bare Land F1). This is consistent with the general machine learning wisdom that feature quality dominates model tuning when the feature set is informative (Domingos, 2012), but it is worth emphasizing because the remote sensing literature often prioritizes model sophistication over feature engineering.

**Second, texture features are critical for Bare Land classification specifically.** The Phase 3 finding that removing vegetation texture drops Bare Land F1 from 0.49 to 0.35, while having a smaller effect on aggregate Macro F1, illustrates a general methodological point: aggregate metrics can mask per-class weaknesses. A study that reports only Macro F1 might conclude that texture is "not critical" and remove it, missing a substantial contribution to the weakest class. This argues for per-class reporting as a standard practice.

**Third, Water/Urban indices are redundant in the presence of base NDWI.** This finding was confirmed independently at both 1000 m and 2000 m block sizes, and at both 26-feature and 31-feature stacks. Base NDWI captures the water signal sufficiently, and additional indices (MNDWI, AWEI, IBI) add noise rather than information. This is consistent with the observation in the spectral indices literature (Xu, 2006; Feyisa et al., 2014) that MNDWI and AWEI are refinements of NDWI for specific applications, but do not necessarily outperform NDWI in a multi-class classification context.

**Fourth, the role of Slope at different block sizes is unresolved.** Slope contributes +0.0022 (1000 m) and +0.0036 (2000 m) to CV F1 and -0.0010 and -0.0012 to Test F1, so no block-size interaction is supported.

- **Methodologically**, it suggests that feature engineering should be evaluated in the context of the block design, not in isolation. A feature that appears useless at one block size may be valuable at another, and vice versa.

- **Physically**, it is consistent with the spatial nature of terrain derivatives: Slope is a local quantity, and its discriminative power depends on having enough spatial extent to distinguish bare land (steep slopes) from built-up (flat areas) and from vegetation (intermediate slopes with vegetation cover).

### 6.2 Comparison with Literature

A numerical comparison with published accuracies is deliberately not given. Reported accuracies depend strongly on the validation protocol (random versus spatial), the label source, the class scheme and the study area, and we could not match our protocol to published studies of Tehran. The relevant figures for this study are the spatial cross-validation estimate (CV Macro F1 0.7512 ± 0.028), the independent-test estimate (Test Macro F1 0.8039, block-bootstrap 95% CI 0.687 to 0.824; Table 11) and the repeated differences between feature sets (Section 5). [Authors: add a comparison table only from sources whose protocol and numbers have been checked against the original publications.]

**Our Bare Land F1 of 0.521 is the weakest result of the model.** This is its primary limitation and likely reflects the difficulty of distinguishing bare land from built-up surfaces in Tehran's spectral environment. Bare land often appears as roofs, roads, or construction sites, all of which are spectrally similar to built-up in Sentinel-2 imagery. The 0.15 drop (F1 0.49 to 0.34) when texture is removed highlights the importance of spatial context for this class.

### 6.3 Limitations

Several limitations of this study should be acknowledged:

**Model-related:**

1. **Bare Land remains weak.** The F1 of 0.522 reflects the intrinsic difficulty of distinguishing bare land from built-up in 10 m Sentinel-2 imagery. Additional texture features (Phase 6) provided a modest improvement, but the ceiling appears to be around 0.55 for this class with current features. Higher-resolution imagery (e.g., 3 m PlanetScope or 0.5 m WorldView-3) would likely be needed for meaningful improvement.

2. **WorldCover as label proxy.** The reference labels are derived from ESA WorldCover 2021 v200, which itself has classification errors. A rigorous QA/QC procedure was applied, but the residual noise in the labels likely caps model performance.

3. **Single temporal snapshot.** The model is trained and evaluated on summer 2025 imagery. Transferability to other seasons or years is untested and should not be assumed.

**Validation-related:**

4. **Variogram failure and fallback.** Variogram fitting on NDVI produced a pure nugget effect, and the fallback block size (1500 m) was used per T03 protocol. Sensitivity analysis confirmed that 2000 m produces the best Test F1, but the failure of the variogram is a limitation that should be reported.

5. **Class distribution mismatch between Test and Development.** The Independent Test has a more balanced class distribution than the Development Pool, which produces higher Macro F1 on Test than on CV. This is documented in the T10 results but is worth noting here: the reported Test F1 of 0.804 should be interpreted alongside the class distribution, not in isolation.

6. **Nested CV with limited block diversity.** While 152 development blocks satisfy the structural minimum, more blocks would produce more stable estimates. The seed sensitivity analysis (std = 0.0015) mitigates this concern but does not eliminate it.

**Leakage and validation-protocol limitations:**

A. **The independent test set was visible during development.** The Phase 3 feature removals and the first adoption of Slope and Texture were made while Test F1 was displayed. In the final runs, the texture window (Phase 6) and the water/urban decision (Phase 6B) are taken from CV F1 (Tex21 has the highest CV F1, 0.7512; F28 beats F31, 0.7512 vs 0.7460), and the same choices would have been made from the test scores, but the adoption of Slope and Texture departed from the pre-registered rule (Section 5.5). The Test Macro F1 of 0.8039 should therefore be treated as a development-stage estimate rather than a clean hold-out result.

B. **Residual spatial autocorrelation in CV.** Outer CV folds drop training samples within 500 m of the validation blocks (Section 4.3), but the inner grid-search folds are block-grouped without a buffer, which is why inner scores (0.80 to 0.87) exceed outer scores (0.65 to 0.79). CV at 1000 m (0.7763) still exceeds CV at 2000 m (0.7512) while the test scores are 0.7932 and 0.8039, consistent with residual autocorrelation between small blocks.

C. **Hyperparameters.** In T09 and Phase 1 the final hyperparameters are selected from inner-CV scores only. Phases 3 to 7 use a fixed XGBoost configuration (max_depth 4, learning_rate 0.1, 200 trees) that was not re-tuned after the radiometric correction.

D. **Labels are not independent ground truth.** The WorldCover 2021 v200 product reports an overall accuracy of 76.7 ± 0.5% globally and 82.1 ± 1.0% for Asia from its own independent validation (Van De Kerchove et al., 2022), so label noise of this order is to be expected. WorldCover 2021 was itself derived from Sentinel-1/2 time series, and "pure" pixels were selected by agreement with it, so the reported accuracy measures agreement with WorldCover rather than with field truth. The labels are from 2021 and the imagery from July 2025, so some disagreement reflects real land-cover change. Only a 200-pixel audit sample provides an independent check.

E. **Test-set size and variance.** The independent test set has 40 blocks. Block-bootstrap 95% intervals are wide (Macro F1 0.687 to 0.824; Bare_land F1 0.407 to 0.605; Table 11), so differences of a few thousandths between feature sets, such as most of those in Sections 5.5 to 5.7, are well within sampling noise and should not be over-interpreted.

F. **Map statistics.** The class shares in the final map are pixel counts of predictions and are not corrected for classification error; area estimates with confidence intervals should follow the error-matrix approach of Olofsson et al. (2014). Mean confidence is computed over all pixels, including those used for training.

**Data-related:**

7. **Sentinel-2 spatial resolution (10 m).** Very small urban features (narrow alleys, small rooftops, individual trees) are below the resolution limit and contribute to mixed pixels. This is a fundamental limitation of the data source.

8. **DEM vertical accuracy.** Copernicus DEM GLO-30 has approximately 4 m vertical accuracy. While adequate for broad terrain analysis, this limits the precision of Slope and Topographic Texture in flat urban areas.

### 6.4 Implications and Future Work

Several directions for future work emerge from this study:

**Methodological:**

1. **Evaluate additional spatial features** such as GLCM texture, morphological profiles, or deep learning embeddings (e.g., from self-supervised models like SatMAE). These may further improve Bare Land classification.

2. **Test the framework on other cities** in the Global South to assess transferability. Whether Slope helps differently at different block sizes (see Section 5.4) should also be tested.

3. **Explore post-processing** to resolve low-confidence pixels using spatial context (e.g., majority filter, Markov random field). The p5 of 54% confidence identifies specific areas where post-processing could help.

**Application-oriented:**

4. **Temporal analysis** using multi-year Sentinel-2 time series could track urban expansion and vegetation change. The current study provides a baseline for such analysis.

5. **Integration with OSM** for real-time updates. OSM data could be used to verify or correct specific features in the land cover map.

6. **Product generation for urban planners.** The full study area map (630 km², 6.3 million pixels) is directly usable for urban planning and environmental monitoring.

### 6.5 Methodological Recommendations

Based on our experience, we offer the following recommendations for future urban land cover classification studies:

1. **Use nested spatial CV** with a locked independent test set. Random CV should be avoided for spatial data.

2. **Report per-class metrics** in addition to aggregate metrics. Aggregate Macro F1 can mask substantial per-class weaknesses.

3. **Conduct a systematic ablation study** to identify feature contributions, rather than including a large feature set without validation.

4. **Test feature-block interactions.** A feature that appears useless at one block size may be valuable at another (Slope at 1000 m, Section 5.4, is a candidate for this).

5. **Use paired t-tests** for feature selection decisions, rather than raw delta thresholds. A small but consistent improvement can be statistically significant, while a large but noisy improvement may not be.

6. **Document the validation protocol explicitly.** This includes variogram results, block size selection rationale, sampling strategy, and any deviations from standard practice.

---

## 7. Conclusion

This study presents a rigorous, spatially-validated land cover classification framework for Tehran, Iran, using Sentinel-2 imagery and XGBoost. Starting from a 29-feature baseline, we conducted a systematic ablation study to identify the optimal feature stack. The key findings are:

1. **Water/Urban indices are redundant.** MNDWI, AWEI, IBI can be removed without loss of accuracy, confirmed independently at 1000 m and 2000 m block sizes and at 26-feature and 31-feature stacks.

2. **Texture is critical for Bare Land.** Removing vegetation texture drops Bare Land F1 from 0.49 to 0.34, a finding masked by aggregate Macro F1 due to class imbalance.

3. **Slope and Topographic Texture improve performance.** Adding these features (with the 21x21 window) yields +0.0151 Test F1 and +0.0372 Bare Land F1 (CV F1 +0.0166), with Bare Land crossing 0.50 for the first time. The decision to adopt them departed from the pre-registered rule (Section 5.5).

4. **The 21x21 texture window is optimal.** Larger windows better capture geomorphological context; multi-scale composition is not beneficial.

5. **Slope and block size remains an open question.** Slope has no measurable marginal contribution at 1000 m or 2000 m (Test F1 -0.0010 and -0.0012), so no interaction is claimed.

The final model achieves a Test Macro F1 of 0.8039 and Test Accuracy of 0.8491 on the locked independent test, with stable performance across seeds (std = 0.0015). Applied to the full study area (630.25 km²), the model produces a land cover map with 75.12% built-up, 17.62% vegetation, 6.98% bare land and 0.27% water, with mean prediction confidence of 87.5%.

The framework and results are directly applicable to urban planning and environmental monitoring in Tehran, and the methodological recommendations (nested spatial CV, per-class reporting, systematic ablation, feature-block interaction testing) should be useful for future urban land cover studies. The primary limitation is Bare Land classification (F1 = 0.521), which likely requires higher-resolution imagery or more sophisticated texture features for meaningful improvement.

---

## Acknowledgments

[To be filled]

## Data Availability

The Sentinel-2 imagery is publicly available from the Copernicus Data Space Ecosystem (https://dataspace.copernicus.eu). ESA WorldCover 2021 v200 is available from https://esa-worldcover.org. OSM data is available from Geofabrik (http://download.geofabrik.de/asia/iran.html). Code and processed data are available at [GitHub repository to be filled].

## Author Contributions

[To be filled]

## Conflicts of Interest

The authors declare no conflict of interest.

## References

[Authors: verify every entry against the publisher record before submission. The twelve studies of Table R1 and the WorldCover manual were checked against the PDF files supplied by the authors; open-access links are listed in docs/REFERENCES_ACCESS.md.]

1. Abdi, A. M. (2020). Land cover and land use classification performance of machine learning algorithms in a boreal landscape using Sentinel-2 data. *GIScience & Remote Sensing*, 57(1), 1-20. https://doi.org/10.1080/15481603.2019.1650447

2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

3. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785-794.

4. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273-297.

5. Dabija, A., Kluczek, M., Zagajewski, B., Raczko, E., Kycko, M., Al-Sulttani, A. H., Tardà, A., Pineda, L., & Corbera, J. (2021). Comparison of support vector machines and random forests for Corine Land Cover mapping. *Remote Sensing*, 13(4), 777. https://doi.org/10.3390/rs13040777

6. Domingos, P. (2012). A few useful things to know about machine learning. *Communications of the ACM*, 55(10), 78-87.

7. Drusch, M., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25-36.

8. Feyisa, G. L., et al. (2014). Automated water extraction index: A new technique for surface water mapping using Landsat imagery. *Remote Sensing of Environment*, 140, 23-35.

9. Frampton, W. J., et al. (2013). Evaluating the capabilities of Sentinel-2 for quantitative estimation of biophysical variables in vegetation. *ISPRS Journal of Photogrammetry and Remote Sensing*, 82, 83-92.

10. Jocea, A. F., Porumb, L., Necula, L., & Raducanu, D. (2025). Sentinel-2 land cover classification: State-of-the-art methods and the reality of operational deployment - a systematic review. *Sustainability*, 17(22), 10324. https://doi.org/10.3390/su172210324

11. Li, D., Gajardo, J., Volpi, M., & Defraeye, T. (2022). Using machine learning to generate an open-access cropland map from satellite images time series in the Indian Himalayan Region. arXiv:2203.14673. https://arxiv.org/abs/2203.14673

12. Ludwig, M., Bahlmann, J., Pebesma, E., & Meyer, H. (2022). Developing transferable spatial prediction models: A case study of satellite based landcover mapping. *International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, XLIII-B3-2022, 135-141. https://doi.org/10.5194/isprs-archives-XLIII-B3-2022-135-2022

13. Maxwell, A. E., et al. (2018). Implementation of machine-learning classification in remote sensing: An applied review. *International Journal of Remote Sensing*, 39(9), 2784-2817.

14. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425-1432.

15. Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods in Ecology and Evolution*, 12(9), 1620-1633.

16. Milà, C., Mateu, J., Pebesma, E., & Meyer, H. (2022). Nearest neighbour distance matching Leave-One-Out Cross-Validation for map validation. *Methods in Ecology and Evolution*, 13(6), 1304-1316. https://doi.org/10.1111/2041-210X.13851

17. Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment*, 148, 42-57.

18. Ouma, Y. O., et al. (2008). Urban-trees extraction from Quickbird imagery using multiscale spectex-filtering and non-parametric classification. *ISPRS Journal of Photogrammetry and Remote Sensing*, 63(3), 333-351.

19. Phiri, D., Simwanda, M., Salekin, S., Nyirenda, V. R., Murayama, Y., & Ranagalage, M. (2020). Sentinel-2 data for land cover/use mapping: A review. *Remote Sensing*, 12(14), 2291. https://doi.org/10.3390/rs12142291

20. Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540.

21. Ramezan, C. A., Warner, T. A., & Maxwell, A. E. (2019). Evaluation of sampling and cross-validation tuning strategies for regional-scale machine learning classification. *Remote Sensing*, 11(2), 185. https://doi.org/10.3390/rs11020185

22. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913-929.

23. Shandu, I. D., Xulu, S., & Gebreslasie, M. (2026). Enhancing land cover classification in the heterogeneous landscape by integrating auxiliary data with Sentinel-2 imagery using the random forest algorithm. *Frontiers in Remote Sensing*, 6, 1697897. https://doi.org/10.3389/frsen.2025.1697897

24. Thanh Noi, P., & Kappas, M. (2018). Comparison of random forest, k-nearest neighbor, and support vector machine classifiers for land cover classification using Sentinel-2 imagery. *Sensors*, 18(1), 18. https://doi.org/10.3390/s18010018

25. Tobler, W. R. (1970). A computer movie simulating urban growth in the Detroit region. *Economic Geography*, 46(sup1), 234-240.

26. Tucker, C. J. (1979). Red and photographic infrared linear combinations for monitoring vegetation. *Remote Sensing of Environment*, 8(2), 127-150.

27. Van De Kerchove, R., Zanaga, D., Xu, P., Tsendbazar, N., & Lesiv, M. (2022). *ESA WorldCover product user manual, version 2.0* (WorldCover_PUM_v2.0). VITO / European Space Agency, 24 October 2022. Data: Zanaga et al. (2022).

28. Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025-3033.

29. Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. https://doi.org/10.5281/zenodo.7254221

30. Zandler, H., Faryabi, S. P., & Ostrowski, S. (2022). Contributions to satellite-based land cover classification, vegetation quantification and grassland monitoring in Central Asian highlands using Sentinel-2 and MODIS data. *Frontiers in Environmental Science*, 10, 684589. https://doi.org/10.3389/fenvs.2022.684589

31. Zha, Y., et al. (2003). Use of normalized difference built-up index in automatically mapping urban areas from TM imagery. *International Journal of Remote Sensing*, 24(3), 583-594.

32. Zhang, T., Su, J., Xu, Z., Luo, Y., & Li, J. (2021). Sentinel-2 satellite imagery for urban land cover classification by optimized random forest classifier. *Applied Sciences*, 11(2), 543. https://doi.org/10.3390/app11020543

---

## Figure Captions

**Figure 1.** Study area location (Tehran, Iran) and boundary polygon used for all analyses.

**Figure 2.** Final 28-feature stack organized by feature groups. Each bar shows the number of features in each group.

**Figure 3.** Ablation study results. (a) Cross-validation Macro F1, (b) Test Macro F1, (c) Bare Land F1. Six feature sets compared: Full (29), No DEM (28), No Texture (26), No Red Edge (25), No WaterUrban (26), Top 10 (10).

**Figure 4.** Row-normalized confusion matrix of the XGBoost classifier on the independent test set. Diagonal values indicate true positive rates per class.

**Figure 5.** XGBoost feature importance (top 15). Importance is computed by gain (the number of times a feature is used to split, weighted by the number of samples).

**Figure 6.** Per-class F1 comparison across the three baseline models (Random Forest, SVM, XGBoost).

**Figure 7.** Final land cover classification map of Tehran (2025). Classes: water (blue), vegetation (green), built-up (red), bare land (tan).

**Figure 8.** Prediction confidence map. Colors indicate the predicted class probability for the most likely class. Mean confidence = 87.5%, median = 95%.

**Figure 9.** Block size sensitivity analysis. Solid line: 26-feature stack (Phase 4a). Dashed line: 28-feature stack (Phase 4b + 6B). The 2000 m block size achieves the best Test Macro F1.

**Figure 10.** Evolution of model performance from T09 baseline to T10 final. Blue bars: Test Macro F1. Orange bars: Bare Land F1. Each step corresponds to a specific feature engineering decision.

---

## Tables

[All tables (1 to 12, including 6a to 6c) are embedded in the text above.]

---

**End of Manuscript**
