# Runbook: re-running the pipeline after the fixes

> **Never copy `experiments/`, `data/` or `configs/config*.yaml` from a downloaded package over your working copy.**
> Earlier packages shipped 23 old result files under `experiments/` (results from before the fixes). Extracting them over a working copy silently replaced fresh results with stale ones (e.g. `T10_Model/metadata.json`, `phase7_summary.json`) and made the T10 scripts "skip" feature sets that were already "done". This package contains code, tests and docs only. Copy `src/`, `tests/` and `docs/`; leave `experiments/`, `data/` and your `configs/` as they are.
> After any update, run `python -m src.evaluation.verify_results` to see which stored result files are stale.

Run everything from the repository root, with the raw data present in `data/`.
Use `python -m <module>` for every script.

| Step | Command | Output to check / send |
|------|---------|------------------------|
| 0 | Back up `data/interim/features`, `data/processed`, `experiments`, `configs/config.yaml` | - |
| 1 | `pip install -r requirements.txt` then `pytest tests -v` | pytest summary |
| 2 | `python -m src.features.build_feature_stack` | `data/interim/features/preprocessing_log.txt` (must show `BOA_ADD_OFFSET = -1000`) |
| 3 | `python -m src.data.extract_samples` | `data/processed/extraction_log_31feat.txt` |
| 4 | `python -m src.data.make_29feat_table` | `data/processed/make_29feat_table_log.txt` |
| 5 | (skip) keep the existing `spatial_blocks.gpkg` and `test_block_ids.json` so the test set stays identical | - |
| 6 | `python -m src.models.train_baseline` then `python -m src.evaluation.t09_analysis` | `experiments/T09/*.json` |
| 7 | `python -m src.models.t10_phase1_hyperparameter --model rf`, then `--model xgb`, then `--model svm` | `experiments/T10/phase1_*/phase1_results.json` |
| 8 | `python -m src.models.t10_svm_combined` | `experiments/T10/svm_combined/*.json` |
| 9 | `python -m src.models.t10_phase3_ablation` | `experiments/T10/phase3_ablation/*.json` |
| 10 | `python -m src.models.t10_phase4_block_size` | `experiments/T10/phase4_block_size/*.json` |
| 11 | `python -m src.models.t10_phase5_slope_texture` | `experiments/T10/phase5_slope_texture/phase5_results.json` |
| 12 | `python -m src.models.t10_phase6_bareland` | `experiments/T10/phase6_bareland/phase6_results.json` |
| 13 | `python -m src.models.t10_phase6b_full_stack` | `experiments/T10/phase6b_full_stack/*.json` |
| 14 | `python -m src.models.t10_phase7_seed_sensitivity` | `experiments/T10/phase7_seed_sensitivity/*.json` |
| 15 | `python -m src.models.t10_phase8_model_selection` | `experiments/T10_Model/*.json`, `configs/config_final.yaml` |
| 16 | Copy the `model_performance` block of `configs/config_final.yaml` into `configs/config.yaml` (keep `cv_buffer_m: 500`) | - |
| 17 | `python -m src.models.t10_rerun_1000m` | `experiments/T10/block_1000m/*.json` |
| 18 | `python -m src.prediction.t11_predict` | `experiments/T11_Prediction/class_statistics.csv` |
| 19 | `python -m src.visualization.t12_paper_figures` and `python -m src.visualization.t13_cartographic_figures` | `docs/figures/` |

Notes

* Phase 5 will now print `REJECT` under the pre-registered CV-only rule. The script still writes all results; the decision to keep Slope and Topographic Texture is a documented protocol deviation (manuscript Section 5.5).
* Only `train_baseline.py` applies the CV buffer (`cv_buffer_m`, metres) so far. The T10 phase scripts still split their CV folds by block ID only.
* The `F28_NoSlope` ablation at 2000 m (needed to test the Slope x block-size hypothesis) has no script yet.
