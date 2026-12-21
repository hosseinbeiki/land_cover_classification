# Data-leakage and technical audit

Status of every issue found when reviewing the repository (WGS04 / WGS04_6 uploads).
"Code" = fixed in this repository; "Re-run" = needs the raw data and a new run;
"Paper" = wording corrected in `docs/manuscript/draft_v1.md`.

## A. Leakage and validity

| # | Issue | Where | Status |
|---|-------|-------|--------|
| 1 | The independent test set was used for model selection (texture window chosen by Test F1; full-stack decision by Test F1; Bare_land test F1 inside the Phase 5 rule). The reported 0.8070 is therefore optimistically biased. | `t10_phase5_slope_texture.py`, `t10_phase6_bareland.py`, `t10_phase6b_full_stack.py` | Code: decisions now use CV F1 and print test deltas for information only. Paper: limitation A. Re-run needed for a clean hold-out number. The CV ranking agrees with the old choices (Tex21 CV 0.7523 is highest; F28 0.7523 > F31 0.7482). |
| 2 | Final hyper-parameters were taken from the outer fold with the best validation F1. | `train_baseline.py` | Code: selected by inner-CV score only (`src/utils/spatial_cv.py`). Re-run. |
| 3 | Outer CV folds had no spatial buffer, so training blocks could touch validation blocks. | `train_baseline.py` | Code: `spatial_cv.cv_buffer_m` (default 500 m) drops training samples within that distance of the validation blocks (`drop_training_near_validation`). A first version that dropped whole neighbouring blocks removed about 75-80% of the training data and most water samples, and was replaced. Re-run (CV numbers will drop slightly). The same guard is applied in all T10 scripts (phases 1, 3-7, SVM combined, 1000 m re-run). |
| 3b | XGBoost crashed (`Invalid classes inferred from unique values of y`) when water, which occupies very few blocks, was missing from an inner training fold; the failed fits were silently scored as NaN. | `LabelSafeXGBClassifier` (`src/utils/estimators.py`) re-encodes labels per fit. |
| 4 | Silent `except TypeError` fallback could have switched the inner CV to ungrouped folds. | `train_baseline.py` | Code: removed. |
| 5 | Phase 5 decision deviated from the pre-registered rule (ΔCV +0.0063 < 0.02 and ΔBare +0.0251 < 0.05 → reject; features were adopted after a post-hoc paired t-test on non-independent folds). | Phase 5 report, manuscript 5.5 | Paper: deviation now stated. Code: rule evaluated on CV only and the deviation is printed. |
| 6 | Reference labels come from ESA WorldCover 2021, itself a Sentinel-1/2 product, and "pure" pixels were selected by agreement with it. Accuracy measures agreement with WorldCover, not field truth. Labels (2021) and imagery (July 2025) are four years apart. | Data design | Paper: limitation D. Needs an independent reference sample to fix. |
| 7 | 40 test blocks, no confidence interval. | Evaluation | Paper: limitation E. Add a block bootstrap when predictions are re-run. |
| 8 | Class shares in the final map are uncorrected pixel counts; probabilities come from a model trained on capped (re-balanced) samples and include training pixels. | T11 | Paper: limitation F. |

Checked and found sound: sampling caps are applied to the training fold only; the SVM scaler lives inside the pipeline (fit per fold); `Water_Mask` is built from imagery bands, not from the label; the development / buffer / independent-test split uses a one-block buffer.

## B. Technical bugs fixed

| # | Issue | Fix |
|---|-------|-----|
| 1 | Every source file lost its first character (`"` in Python, `#` in YAML); no module could be imported and `config.yaml` could not be parsed. | Restored. |
| 2 | Stray `i` before `import os` in 16 scripts. | Removed. |
| 3 | UTF-8 text double-encoded (`â€”`) in docstrings and config. | Decoded. |
| 4 | `validate_config` only accepted the 29-feature baseline and keys (`experiment`, `models`, `water_urban_indices`) the final config does not have. | Accepts both stacks; checks that MNDWI / AWEI / IBI are absent from the 28-feature stack. |
| 5 | `test_config_loads` expected 9 features. | Updated; two config-validation tests added. |
| 6 | `local_std` replaced NaN by 0 (biased texture at masked pixels and study-area edges) and used the float32 `E[x²]−E[x]²` formula. | NaN-aware window statistics in float64. Features must be rebuilt for the change to take effect. |
| 7 | Manuscript said XGBoost used class weighting; the code only uses sampling caps (class weights are for RF/SVM). | Paper corrected. |
| 8 | Word-export escapes (`\#`, `\*\*`, `&#x20;`), broken front matter and tables, CRLF line endings. | Cleaned. |
| 9 | README paths corrupted; CITATION name mismatches. | Fixed. |
| 10 | **Radiometric offset not applied.** The scene is processing baseline N0511, whose L2A bands are stored as DN = reflectance × 10000 + 1000. `build_feature_stack.py` divided by 10000 without subtracting the 1000 offset, so every band, ratio index (NDVI, NDWI, NDBI, BSI, ...), EVI/MSAVI constant and the water-mask thresholds were computed on biased values (B4 mean 3214 instead of ≈2214). | `apply_boa_offset` / `get_boa_offset` added (offset read from `MTD_MSIL2A.xml`, fallback by baseline number); applied to all spectral bands before indices and masking. Whole pipeline must be re-run. |
| 11 | The step that turns `class_table_31feat.csv` into `class_table_29feat.csv` (NaN rows, one record per 10 m cell, drop GNDVI/UI_urban) existed only as a manual step. | `src/data/make_29feat_table.py` added. |

Note on the water mask: the thresholds 2500 / 1800 were originally applied to offset-inflated DN (true reflectance 0.15 / 0.08). Keeping the same numbers on corrected values loosened the mask (0.02% of built-up and 0.07% of bare-land samples became false water, 0 before), so the thresholds are now 1500 / 800, which preserves the physical boundary validated in T06. `src/data/recompute_water_mask.py` updates the table column; the raster must be rebuilt for T11.

Observed effect of the offset fix on the features (`diag_offset_effect.csv`): reflectance bands shift by exactly -1000 and trees are unaffected, but ratio indices change non-linearly, most for dark pixels (water): NDBI, BSI, NDBI_NDVI_ratio and NDWI shift by 8-14 old IQRs and BAEI spreads 5.7x wider. The SVM (RBF + StandardScaler, only ~300 water samples after the 20,000-sample cap) lost the water class (F1 0.98 -> 0.24); `diag_svm_scaling.py` confirmed the cause: clipping every feature to its training 0.5-99.5 percentiles before StandardScaler restores water (F1 0.99, recall 0.999, macro F1 0.744 on a 200k test sample) while RobustScaler does not help, QuantileTransformer helps partly (water F1 0.69) and keeping all 1,432 water samples helps partly (0.63). All SVM pipelines now start with `Winsorizer` (`src/utils/estimators.py`).

| 12 | The resumable T10 scripts skipped any feature set already stored ("already completed, skipping"), so after the data fix phases 4-7 re-reported OLD numbers and Phase 8 copied the OLD seed-42 model. | `src/utils/results_cache.py`: phases 4, 5, 6, 6B, 7 and the 1000 m re-run fingerprint their inputs and move stale results aside before recomputing. |
| 13 | T10 Phase 1 still chose final hyper-parameters from the best outer fold. | Now selected by inner-CV score. |
| 14 | Phase 3 printed H2 "REJECTED (not critical)" while its own table marked the same drop (CV -0.0215, Test -0.0553, Bare_land F1 0.49 -> 0.34) as notable. | Output now shows the test delta and a note; the manuscript already says texture is critical for Bare_land. |

| 15 | Delivery bug (mine): packages up to v12 shipped 23 old result files under `experiments/`; extracting them over a working copy overwrote fresh JSON results. | `experiments/` removed from the package; `src/evaluation/verify_results.py` detects stale result files; `src/evaluation/check_raster_table_consistency.py` checks that the T11 rasters match the training table. |

| 16 | **Unverifiable references.** The manuscript's literature review relied on entries that could not be matched to real publications (Ghosh 2022, Karimi 2021, Zhang 2021, Poulter 2019) or whose title, venue or content was wrong (Talukdar 2020 is a review, not a Tehran study; Phan 2020 is Thanh Noi & Kappas 2018; Milà 2022 is the NNDM paper in Methods in Ecology and Evolution), together with specific accuracies attributed to them (Table 13). Those entries, claims and the comparison table were removed; Milà, Talukdar, Thanh Noi & Kappas, Zanaga (WorldCover) and Olofsson were added with verified details. Unsupported numeric claims ("5 to 20 percentage points", "up to 50%", "typical published Bare Land F1 0.60-0.75") were removed. The twelve studies of Table R1 and the WorldCover manual were then verified against the PDF files supplied by the authors (`docs/Literature_Review_Matrix_verified.xlsx` lists corrections to the authors' own matrix); the other entries were not individually re-verified. | Manuscript. Authors must check every reference against the publisher record. |

Known remaining limits: the XGBoost early-stopping holdout in Phase 1 is a random 15% of the training rows (not block-based), and the inner-CV grids are block-grouped but unbuffered, which is why inner scores (0.80-0.87) are higher than outer scores (0.65-0.79).

## C. Claims corrected in the manuscript

* "+0.0108 Test F1 and +0.0351 Bare_land F1" mixed two stacks. Slope + Tex(9×9) over Set_E is +0.0109 / +0.0251; the final stack (Tex 21×21) is +0.0157 / +0.0352 (CV +0.0117). The text now uses the final-stack figures.
* The "Slope × Block Size interaction" compared +0.0013 (1000 m, `F28_Tex21` vs `F28_NoSlope`) with +0.0110 at 2000 m, which equals `F28_Tex21` minus `Set_E_plus_Slope` (0.8070 − 0.7960), i.e. the texture effect, not a Slope ablation. The 1000 m and 2000 m test sets also contain different blocks. The claim has been downgraded to a hypothesis.

## D. To do with the raw data

1. Re-run T09 and T10 with `cv_buffer_m` and the CV-based decisions.
2. Run `F28_NoSlope` at 2000 m on the 2000 m test set.
3. Report block-bootstrap intervals on the test metrics and an independent accuracy assessment.
4. Rebuild the three `*_std` features with the NaN-aware `local_std`, then retrain.
5. Apply error-matrix area estimation to the final map.
