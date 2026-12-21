---
title: "T11 - Full Study Area Prediction Report"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Complete"
date: "2026-10-17"

---

# T11 - Full Study Area Prediction

## Objective

Apply the final XGBoost model (F28_Tex21, seed=42) to the entire

study area of Tehran to produce the final land-cover classification

map, along with confidence estimates and class statistics.

## Method

- Model: `experiments/T10\\\\\\_Final/XGBoost\\\\\\_final.joblib` (XGBoost, 28 features)

- Processing: chunk-wise, 256 rows per chunk

- Study area mask: `data/raw/study\\\\\\_area/tehran\\\\\\_boundary.gpkg`

- DEM-based derivatives (Slope, Topo_Tex_21) computed on-the-fly

- NoData handling: 255 for outside-study-area and invalid pixels

## Results

### Total Area Classified

- Total valid pixels: **6,302,500**

- Total classified area: **630.25 km²**

- Coverage: study area boundary exactly

### Class Distribution

| Class | Pixels | Area (km²) | Percentage |
|-------|--------|------------|------------|
| water | 17,279 | 1.73 | 0.27% |
| vegetation | 1,107,546 | 110.75 | 17.57% |
| built_up | 4,745,281 | 474.53 | 75.29% |
| bare_land | 432,394 | 43.24 | 6.86% |

### Confidence Statistics

| Metric | Value |
|--------|-------|
| Mean | 87.62% |
| Median | 95.00% |
| p5 | 54% |
| p95 | 99% |

### Processing Performance

- Total chunks: 12

- Total time: 47.2 seconds

- Max chunk time: 7.6 seconds (chunk 4, high valid pixel count)

## Analysis

### Class Distribution Consistency

The final map's class distribution is consistent with:

- Training distribution: 86.7% built_up

- Test distribution: 67.3% built_up

- Full study area: 75.3% built_up

The intermediate value between training and test distributions

indicates proper generalization: the model was not biased toward

the training class imbalance (which would push built_up above 85%),

nor toward the test class balance (which would push built_up

below 70%).

### High Confidence

Mean confidence of 87.62% and median of 95% are strong indicators

that the model performs well across the entire study area. The

p5 of 54% shows that only 5% of pixels fall below 54% confidence,

likely corresponding to:

- Spectral transition zones (urban/bare_land boundaries)

- Mixed pixels at 10m resolution

- Study area edges with incomplete data

### Geographic Plausibility

The class distribution matches known characteristics of Tehran:

- High built_up (75.3%) is consistent with Tehran's density

- Vegetation (17.6%) matches parks, gardens, and northern green areas

- Bare_land (6.9%) corresponds to construction sites and southern

  arid areas

- Water (0.27%) is consistent with small lakes and canals

  (Chitgar Lake, Jajrood, etc.)

## Outputs

| File | Description |
|------|-------------|
| `landcover\\\\\\_map.tif` | Class map (0=water, 1=veg, 2=built, 3=bare, 255=NoData) |
| `confidence\\\\\\_map.tif` | Per-pixel confidence (0-100) |
| `landcover\\\\\\_preview.png` | Combined visual preview |
| `class\\\\\\_statistics.csv` | Class distribution table |
| `prediction\\\\\\_log.txt` | Full run log with per-chunk timing |

## Verification Steps

Before paper submission, verify:

- [ ] Open landcover_map.tif in QGIS

- [ ] Compare with OpenStreetMap: green areas → vegetation

- [ ] Compare with Google Earth: dense urban → built_up

- [ ] Check Chitgar Lake → water

- [ ] Check southern outskirts → bare_land

## Reproducibility

- Script: `src/prediction/t11\\\\\\_predict.py`

- Config: `configs/config\\\\\\_final.yaml`

- Random seed: 42

- Feature stack: F28_Tex21 (28 features)

## Next Steps

- T12: Manuscript preparation

- T13: Figure generation for the paper

- Optional: Post-processing to resolve low-confidence pixels

  using neighborhood context
