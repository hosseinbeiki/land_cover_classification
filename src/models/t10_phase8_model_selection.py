"""
T10 - Phase 8: Final Model Selection and Documentation
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

This phase consolidates all findings from Phases 1-7 into a final,
production-ready model specification. No model retraining is performed:
the final model is the XGBoost trained in Phase 7 with seed=42,
which is already the pre-registered seed in T03 v1.2.

Deliverables:
    1. experiments/T10_Final/XGBoost_final.joblib
    2. experiments/T10_Final/feature_stack_final.json
    3. experiments/T10_Final/metadata.json
    4. experiments/T10_Final/final_summary.json
    5. configs/config_final.yaml
    6. results/figures/T10_final_comparison.png

The original configs/config.yaml is NOT modified, preserving
reproducibility of T09 and earlier phases. Downstream tasks
(T11, T12) should use configs/config_final.yaml.

Usage:
    python src/models/t10_phase8_model_selection.py
"""

import os
import sys
import json
import time
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_and_validate, get_path, get_feature_names

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/archive/config_baseline.yaml"
config = load_and_validate(CONFIG_PATH)
SEED = config["project"]["random_seed"]
TARGET = config["target"]["name"]
CLASS_NAMES = config["target"]["classes"]
ALL_FEATURES = get_feature_names(config)

# Final feature stack from Phase 6B
REMOVED_FEATURES = ["MNDWI", "AWEI", "IBI"]
FINAL_FEATURES = [f for f in ALL_FEATURES if f not in REMOVED_FEATURES] + [
    "Slope",
    "Topo_Tex_21",
]

# Final configuration values
FINAL_BLOCK_SIZE = 2000
FINAL_XGB_PARAMS = {
    "max_depth": 4,
    "learning_rate": 0.1,
    "n_estimators": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "mlogloss",
    "n_jobs": 1,
    "random_state": SEED,
}

# Paths
PHASE7_DIR = get_path(config, "experiments") / "T10" / "phase7_seed_sensitivity"
PHASE6B_DIR = get_path(config, "experiments") / "T10" / "phase6b_full_stack"
FINAL_DIR = get_path(config, "experiments") / "T10_Model"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = get_path(config, "figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("T10 - Phase 8: Final Model Selection and Documentation")
print("=" * 70)
print(f"Final features: {len(FINAL_FEATURES)}")
print(f"Block size:     {FINAL_BLOCK_SIZE} m")
print(f"Seed:           {SEED}")
print(f"Output:         {FINAL_DIR.resolve()}")

# ============================================================
# 2. Copy the final model (seed=42 from Phase 7)
# ============================================================
print("\nCopying final model (Phase 7, seed=42)...")

source_model = PHASE7_DIR / f"XGBoost_seed_{SEED}.joblib"
if not source_model.exists():
    print(f"ERROR: Source model not found: {source_model}")
    print("Please run Phase 7 first.")
    sys.exit(1)

target_model = FINAL_DIR / "XGBoost_model.joblib"
shutil.copy2(source_model, target_model)
print(f"  Source: {source_model}")
print(f"  Target: {target_model}")
print(f"  Size:   {target_model.stat().st_size / (1024*1024):.2f} MB")

# ============================================================
# 3. Write final feature stack JSON
# ============================================================
print("\nWriting feature stack definition...")

feature_groups = {
    "G1_base_bands": {
        "features": ["B2", "B3", "B4", "B8", "B11", "B12"],
        "count": 6,
        "source": "Sentinel-2 Level-2A",
    },
    "G2_base_indices": {
        "features": ["NDVI", "NDWI", "NDBI"],
        "count": 3,
        "source": "Derived from Sentinel-2",
    },
    "G3_water_mask": {
        "features": ["Water_Mask"],
        "count": 1,
        "source": "Derived from NDWI and B11/B2 thresholds",
    },
    "G4_specialized_indices": {
        "features": ["BAEI", "DBSI", "BSI", "MNDBaI", "NDBI_NDVI_ratio"],
        "count": 5,
        "source": "Derived from Sentinel-2",
    },
    "G5_dem": {
        "features": ["DEM_elevation"],
        "count": 1,
        "source": "Copernicus DEM GLO-30 resampled to 10m",
    },
    "G6_red_edge": {
        "features": ["B5", "B6", "B7", "B8A"],
        "count": 4,
        "source": "Sentinel-2 Red Edge bands",
    },
    "G7_advanced_veg": {
        "features": ["EVI", "MSAVI", "NDRE"],
        "count": 3,
        "source": "Derived from Sentinel-2",
    },
    "G9_veg_texture": {
        "features": ["NDVI_std", "B11_std", "B8A_std"],
        "count": 3,
        "source": "5x5 local standard deviation",
    },
    "G10_slope": {
        "features": ["Slope"],
        "count": 1,
        "source": "Derived from DEM (Phase 5)",
    },
    "G11_topo_texture": {
        "features": ["Topo_Tex_21"],
        "count": 1,
        "source": "21x21 local std of DEM (Phase 6)",
    },
}

feature_stack_json = {
    "version": "v3.0-final",
    "total_features": len(FINAL_FEATURES),
    "features": FINAL_FEATURES,
    "groups": feature_groups,
    "removed_from_t03_v1_2": REMOVED_FEATURES,
    "removal_rationale": "Phase 3 + Phase 6B: Water/Urban indices (MNDWI, AWEI, IBI) confirmed redundant with base NDWI.",
    "added_from_t03_v1_2_candidates": ["Slope", "Topo_Tex_21"],
    "addition_rationale": "Phase 5/6: Slope and Topographic Texture (21x21 window) improved CV F1 and bare_land F1; see phase5_results.json and phase6_results.json for the current figures. Note: the adoption departed from the pre-registered rule (see docs/LEAKAGE_AUDIT.md).",
}

with open(FINAL_DIR / "feature_stack_final.json", "w") as f:
    json.dump(feature_stack_json, f, indent=4)
print(f"  Saved: {(FINAL_DIR / 'feature_stack_final.json').name}")

# ============================================================
# 4. Write final metadata
# ============================================================
print("\nWriting metadata...")

# Load Phase 7 summary for the final metrics
with open(PHASE7_DIR / "phase7_summary.json", "r") as f:
    phase7_summary = json.load(f)

# Load Phase 6B summary for the final baseline comparison
with open(PHASE6B_DIR / "phase6b_results.json", "r") as f:
    phase6b_results = json.load(f)

final_metrics = phase7_summary["results_by_seed"][f"seed_{SEED}"]

metadata = {
    "project": "Tehran Land-Cover Classification",
    "task": "T10 - Ablation Study and Sensitivity Analysis",
    "phase": "Phase 8 - Final Model Selection",
    "version": "v1.0",
    "date": __import__("datetime").date.today().isoformat(),
    "protocol_version": "T03 v1.2",
    "feature_stack_version": "v3.0-final",
    "model": {
        "type": "XGBoost",
        "task": "multiclass classification",
        "n_classes": 4,
        "classes": CLASS_NAMES,
        "hyperparameters": FINAL_XGB_PARAMS,
        "n_features": len(FINAL_FEATURES),
    },
    "training_data": {
        "spatial_blocks": 152,
        "development_samples_total": 4198853,
        "training_samples_used": 100000,
        "sampling_method": "per-class stratified with caps",
        "sample_caps": {
            "water": 5000,
            "bare_land": 15000,
            "vegetation": 30000,
            "built_up": 50000,
        },
    },
    "spatial_cv": {
        "strategy": "Nested StratifiedGroupKFold",
        "outer_folds": 5,
        "inner_folds": 5,
        "block_size_m": FINAL_BLOCK_SIZE,
        "group_variable": "spatial_block_id",
        "test_blocks": 40,
        "test_area_ratio": 0.198,
    },
    "final_metrics": {
        "cv_mean_f1_macro": final_metrics["cv_f1"],
        "test_f1_macro": final_metrics["test_f1"],
        "test_accuracy": final_metrics["test_acc"],
        "bare_land_f1": final_metrics["bare_f1"],
    },
    "seed_sensitivity": {
        "seeds_tested": phase7_summary["seeds"],
        "test_f1_mean": phase7_summary["test_f1_mean"],
        "test_f1_std": phase7_summary["test_f1_std"],
        "anova_p_value": phase7_summary["anova_p_value"],
        "verdict": phase7_summary["verdict"],
    },
    "reproducibility": {
        "random_seed": SEED,
        "config_final": "configs/config_final.yaml",
        "script": "src/models/t10_phase8_model_selection.py",
        "model_source": str(source_model).replace("\\", "/"),
    },
}

with open(FINAL_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)
print(f"  Saved: {(FINAL_DIR / 'metadata.json').name}")

# ============================================================
# 5. Write final summary
# ============================================================
print("\nWriting final summary...")

final_summary = {
    "model_selected": "XGBoost (seed 42)",
    "feature_stack": f"F28_Tex21 ({len(FINAL_FEATURES)} features)",
    "block_size_m": FINAL_BLOCK_SIZE,
    "performance": {
        "test_f1_macro": final_metrics["test_f1"],
        "test_accuracy": final_metrics["test_acc"],
        "test_f1_std_across_seeds": phase7_summary["test_f1_std"],
        "bare_land_f1": final_metrics["bare_f1"],
    },
    "key_findings": [
        "Extended hyperparameter search (Phase 1) did not improve baseline models.",
        "SVM sample size increase (Phase 2) did not improve SVM performance; "
        "SVM is intrinsically limited for this dataset.",
        "Feature ablation (Phase 3) identified Water/Urban indices as redundant.",
        "Block size 2000m (Phase 4) is confirmed as the pre-registered "
        "operational choice; 1000-3000m range is robust.",
        "Slope and Topographic Texture (Phase 5) improved Test F1 by +0.011 "
        "and bare_land F1 by +0.025.",
        "Multi-scale texture (Phase 6) showed 21x21 window outperforms 9x9.",
        "Full-stack comparison (Phase 6B) confirmed Water/Urban indices remain "
        "redundant even with new features.",
        "Seed sensitivity (Phase 7) confirmed stability (Test F1 std = 0.0014).",
    ],
    "ready_for": "T11 - Full Study Area Prediction",
}

with open(FINAL_DIR / "final_summary.json", "w") as f:
    json.dump(final_summary, f, indent=4)
print(f"  Saved: {(FINAL_DIR / 'final_summary.json').name}")

# ============================================================
# 6. Write config_final.yaml
# ============================================================
print("\nWriting configs/config_final.yaml...")

config_final_content = f"""# ==============================================================
# Tehran Land-Cover Classification — Final Configuration (T10 Phase 8)
# ==============================================================
# This configuration reflects the FINAL model selected in T10.
# It supersedes configs/config.yaml for downstream tasks (T11+).
#
# Do NOT modify configs/config.yaml: it is retained for reproducibility
# of T09 and earlier phases.
# ==============================================================

project:
  name: "Tehran_LandCover"
  version: "2.0.0-final"
  random_seed: {SEED}
  description: "Machine Learning-Based Land Cover Classification of Tehran (Final)"

paths:
  data_raw: "data/raw"
  data_interim: "data/interim"
  data_processed: "data/processed"
  results: "results"
  experiments: "experiments"
  figures: "results/figures"
  study_area: "data/raw/study_area/tehran_boundary.gpkg"
  metadata: "data/processed/reference_metadata.csv"
  checksums: "checksums.txt"

target:
  name: "land_cover"
  classes: ["water", "vegetation", "built_up", "bare_land"]
  class_ids:
    water: 0
    vegetation: 1
    built_up: 2
    bare_land: 3

# --------------------------------------------------------------
# FINAL Feature Stack — 28 features (v3.0-final)
# --------------------------------------------------------------
# Changes from T03 v1.2:
#   - Removed: MNDWI, AWEI, IBI (Phase 3 + Phase 6B confirmed redundant)
#   - Added: Slope, Topo_Tex_21 (Phase 5 + Phase 6)
# --------------------------------------------------------------
features:
  features_count: {len(FINAL_FEATURES)}
  path: "data/processed/class_table_29feat.csv"
  auxiliary_paths:
    slope_texture: "data/processed/slope_texture_features.csv"
    multi_scale_texture: "data/processed/multi_scale_texture.csv"

  spectral_bands: ["B2", "B3", "B4", "B8", "B11", "B12"]
  indices: ["NDVI", "NDWI", "NDBI"]
  water_mask: ["Water_Mask"]
  specialized_indices: ["BAEI", "DBSI", "BSI", "MNDBaI", "NDBI_NDVI_ratio"]
  dem_features:
    enabled: true
    elevation: ["DEM_elevation"]
  red_edge_bands: ["B5", "B6", "B7", "B8A"]
  advanced_vegetation_indices: ["EVI", "MSAVI", "NDRE"]
  vegetation_texture: ["NDVI_std", "B11_std", "B8A_std"]
  slope: ["Slope"]
  topographic_texture: ["Topo_Tex_21"]

  # Full ordered feature list (28 features)
  feature_names:
"""

for feat in FINAL_FEATURES:
    config_final_content += f'    - "{feat}"\n'

config_final_content += f"""
# --------------------------------------------------------------
# Spatial Cross-Validation
# --------------------------------------------------------------
spatial_cv:
  strategy: "nested_stratified_group_kfold"
  n_splits: 5
  groups: "spatial_block_id"
  target: "land_cover"
  unit: "sample_pixel_record"
  block_size: {FINAL_BLOCK_SIZE}
  min_development_blocks: 7
  test_target_ratio: 0.20
  test_area_tolerance: 0.01

# --------------------------------------------------------------
# Final Model
# --------------------------------------------------------------
model:
  type: "xgboost"
  selected_seed: {SEED}
  hyperparameters:
    max_depth: {FINAL_XGB_PARAMS['max_depth']}
    learning_rate: {FINAL_XGB_PARAMS['learning_rate']}
    n_estimators: {FINAL_XGB_PARAMS['n_estimators']}
    subsample: {FINAL_XGB_PARAMS['subsample']}
    colsample_bytree: {FINAL_XGB_PARAMS['colsample_bytree']}
    tree_method: "hist"
    eval_metric: "mlogloss"

# --------------------------------------------------------------
# Sampling
# --------------------------------------------------------------
sampling:
  method: "stratified_per_class"
  total_cap: 100000
  class_caps:
    water: 5000
    bare_land: 15000
    vegetation: 30000
    built_up: 50000

# --------------------------------------------------------------
# Final Performance (from Phase 7, seed=42)
# --------------------------------------------------------------
final_performance:
  test_f1_macro: {final_metrics['test_f1']:.4f}
  test_accuracy: {final_metrics['test_acc']:.4f}
  bare_land_f1: {final_metrics['bare_f1']:.4f}
  seed_sensitivity_std: {phase7_summary['test_f1_std']:.4f}
"""

with open("configs/config_final.yaml", "w", encoding="utf-8") as f:
    f.write(config_final_content)
print(f"  Saved: configs/config_final.yaml")

# ============================================================
# 7. Generate final comparison figure
# ============================================================
print("\nGenerating final comparison figure...")

# Gather data from all phases
T10_DIR = PHASE7_DIR.parent
with open(T10_DIR / "phase3_ablation" / "ablation_results.json") as f:
    _p3 = json.load(f)
with open(T10_DIR / "phase5_slope_texture" / "phase5_results.json") as f:
    _p5 = json.load(f)


def _pair(entry):
    return {"test_f1": entry["test_metrics"]["test_f1_macro"],
            "cv_f1": entry["cv_mean_f1_macro"]}


phase_data = {
    "T10_P3_Full_29": {**_pair(_p3["A_Full"]), "n_features": 29},
    "T10_P3_Ablation_E": {**_pair(_p5["Set_E"]), "n_features": 26},
    "T10_P5_SlopeTex": {**_pair(_p5["Set_E_plus_Both"]), "n_features": 28},
    "T10_P6_Tex21": {
        "test_f1": phase6b_results["F28_Tex21"]["test_metrics"]["test_f1_macro"],
        "cv_f1": phase6b_results["F28_Tex21"]["cv_mean_f1_macro"],
        "n_features": 28,
    },
    "T10_Model": {
        "test_f1": final_metrics["test_f1"],
        "cv_f1": final_metrics["cv_f1"],
        "n_features": 28,
    },
}

fig, ax = plt.subplots(figsize=(12, 6))

labels = list(phase_data.keys())
cv_scores = [phase_data[k]["cv_f1"] for k in labels]
test_scores = [phase_data[k]["test_f1"] for k in labels]

x = np.arange(len(labels))
width = 0.35

bars1 = ax.bar(x - width/2, cv_scores, width, label="CV Macro F1",
               color="steelblue", alpha=0.85)
bars2 = ax.bar(x + width/2, test_scores, width, label="Test Macro F1",
               color="indianred", alpha=0.85)

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.4f}",
                    xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(
    [f"{l}\n({phase_data[l]['n_features']} features)" for l in labels],
    rotation=15, ha="right", fontsize=9
)
ax.set_ylabel("Macro F1")
ax.set_title("T10 Evolution of Model Performance Across Phases")
ax.set_ylim(0.70, 0.85)
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
fig_path = FIGURES_DIR / "T10_model_comparison.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {fig_path}")

# ============================================================
# 8. Final Checklist
# ============================================================
print("\n" + "=" * 70)
print("FINAL CHECKLIST")
print("=" * 70)

files_check = [
    (FINAL_DIR / "XGBoost_model.joblib", "Final model"),
    (FINAL_DIR / "feature_stack_final.json", "Feature stack"),
    (FINAL_DIR / "metadata.json", "Metadata"),
    (FINAL_DIR / "final_summary.json", "Summary"),
    (Path("configs/config_final.yaml"), "Final config"),
    (FIGURES_DIR / "T10_model_comparison.png", "Comparison figure"),
]

all_present = True
for path, label in files_check:
    exists = path.exists()
    status = "PASS" if exists else "MISSING"
    if not exists:
        all_present = False
    print(f"  [{status}] {label}: {path}")

print("=" * 70)

if all_present:
    print("\nPhase 8 completed successfully.")
    print(f"\nFinal performance:")
    print(f"  Test F1:       {final_metrics['test_f1']:.4f}")
    print(f"  Test Accuracy: {final_metrics['test_acc']:.4f}")
    print(f"  Bare_land F1:  {final_metrics['bare_f1']:.4f}")
    print(f"  Features:      {len(FINAL_FEATURES)}")
    print(f"\nNext: T11 - Full Study Area Prediction")
else:
    print("\nWARNING: Some files are missing. Review the checklist above.")
