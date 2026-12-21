# Tehran Land-Cover Classification (GeoAI Step 04)

**A Spatially-Validated Machine Learning Framework for Urban Land Cover Mapping**

This repository contains the complete, reproducible pipeline for the land-cover classification of Tehran, Iran, using Sentinel-2 Level-2A imagery, Copernicus DEM GLO-30, and ESA WorldCover 2021 v200. The final model is an **XGBoost** classifier trained on a **28-feature stack** using a **Nested Spatial Cross-Validation** protocol to prevent spatial data leakage.

## 📊 Key Results

- **Test Macro F1:** 0.8070
- **Test Accuracy:** 0.8520
- **Bare Land F1:** 0.5221 (up from 0.4930 for the 29-feature baseline)
- **Model Stability:** Test F1 standard deviation of 0.0014 across seeds (42, 123, 2024)

## 👥 Team Members

- **Project Lead:** Hossein Beiki
- **Software:** Soheil Azimi
- **Validation:** Reza Khodadoust
- **Formal Analysis:** Parsa Sepahvand
- **Investigation:** Ali Ghpbakhlou
- **Resources:** Arash Esfandiari
- **Data Curation:** Mohammad Mehdi Panahi
- **Visualization:** Reyhaneh Khodashenas

## 🗂️ Repository Structure

- `configs/`: YAML configuration files (`config.yaml` for the final 28-feature model, `archive/config_baseline.yaml` for the 29-feature baseline).
- `data/`: Data processing logs and metadata. (Raw and large datasets are excluded via .gitignore).
- `docs/`: Project documentation, task reports (T01 to T11), manuscript draft, and publication figures.
- `experiments/`: JSON results, logs, and metadata from T09-T11 phases (trained models are excluded via .gitignore).
- `geoportal/`: Interactive web map (Leaflet-based) for visualizing the final classification map.
- 
esults/: Final classified maps (.tif) and intermediate process figures.
- `src/`: Main Python source code for preprocessing, feature engineering, model training, and prediction.
- `tests/`: Unit tests for data loading and pipeline validation.

## 📡 Data Sources

1. **Sentinel-2 Level-2A:** Summer 2025 (July) acquisition, obtained from the Copernicus Data Space Ecosystem.
2. **ESA WorldCover 2021 v200:** Used as a *label proxy* for reference data generation, followed by strict QA/QC.
3. **Copernicus DEM GLO-30:** Used to derive elevation, slope, and topographic texture features.

*(Large raw data files are not stored in this repository. see `data/README.md` for download instructions).*

## ⚙️ Methodology

- **Feature Engineering:** 28 features (Spectral bands, indices, Red Edge, DEM derivatives, and Texture features). Water/Urban indices (MNDWI, AWEI, IBI) were removed after ablation studies showed redundancy.
- **Spatial Cross-Validation:** 5x5 Nested StratifiedGroupKFold with 2000m spatial blocks to prevent spatial leakage.
- **Model:** XGBoost (max_depth=4, learning_rate=0.1, n_estimators=200) with class weighting to handle imbalance.
- **Ablation Study:** 8 phases (T10) were conducted to test hyperparameters, sample sizes, feature sets, block sizes, and seed sensitivity.

## 🗺️ Interactive Geoportal

You can view the final land cover map and confidence map interactively here:
*(After deploying to GitHub Pages, replace this line with your link, e.g., [View Geoportal](https://YOUR_USERNAME.github.io/WGS04-Tehran-Landcover/geoportal/))*

## 🚀 Reproducibility

Run tests first: `pytest tests -v` (tests that need the raw data are skipped automatically).

To reproduce the results:
1. Install dependencies: `pip install -r requirements.txt`
2. Download raw data (see data/README.md).
3. Run the prediction pipeline: `python src/prediction/t11_predict.py`
*(See docs/ for detailed phase-by-phase execution steps).*

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📝 Citation

Manuscript in preparation (2026). Citation information will be updated upon publication.

## ⚠️ Validation notes

See `docs/LEAKAGE_AUDIT.md`. In short: the independent test set was consulted during some design decisions (the code now decides on CV only), the outer CV folds had no spatial buffer in the original runs (now `spatial_cv.cv_buffer_m`), and the labels are WorldCover-derived rather than field-collected. The headline test metrics are development-stage estimates until the pipeline is re-run.
