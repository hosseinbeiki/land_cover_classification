# Experiments

This folder stores outputs of individual model experiments.

## Naming Convention

{date}{model}{features}_seed{seed}/

**Example:**

2026-10-15_rf_ndvi-ndwi-seed42/

**Components:**

- **date**: `YYYY-MM-DD` (ISO format)

- **model**: `rf` (Random Forest), `svm`, `xgb` (XGBoost), `cnn`

- **features**: Hyphen-separated feature names, e.g., `ndvi-ndwi`, `all-bands`

- **seed**: Random seed value (default: `42`)

## Folder Structure

Every experiment folder contains:

{experiment_id}/

├── config.yaml ← Copy of the config used

├── metadata.json ← Experiment metadata

├── metrics.json ← Evaluation metrics

├── logs/ ← Training logs

│ └── train.log

├── outputs/ ← Trained models (gitignored)

├── figures/ ← Experiment-specific plots

└── README.md ← Short description

## File Contents

| File | Purpose |

| :--- | :--- |

| `config.yaml` | Exact config used (copy) |

| `metadata.json` | Experiment info (model, features, seed, git_commit, spatial_cv) |

| `metrics.json` | Results (OA, Kappa, F1, per-class metrics) |

| `logs/train.log` | Training output |

| `outputs/` | Model files (`.pkl`, `.joblib`) — gitignored |

| `figures/` | Plots specific to this experiment |

## Example `metadata.json`

```json

{

&#x20; "experiment_id": "2026-10-15_rf_ndvi-ndwi_seed42",

&#x20; "date": "2026-10-15T10:30:00",

&#x20; "model": "random_forest",

&#x20; "features": \["NDVI", "NDWI"],

&#x20; "seed": 42,

&#x20; "git_commit": "abc1234",

&#x20; "spatial_cv": {

&#x20;   "block_size": 1000,

&#x20;   "n_splits": 5

&#x20; },

&#x20; "hyperparameters": {

&#x20;   "n_estimators": 500,

&#x20;   "max_depth": null

&#x20; },

&#x20; "notes": "First RF experiment"

}

##Example metrics.json

{
  "overall_accuracy": 0.87,
  "kappa": 0.82,
  "f1_macro": 0.85,
  "f1_weighted": 0.87,
  "confusion_matrix": [[...], ...],
  "per_class": {
    "water":      {"precision": 0.88, "recall": 0.85, "f1": 0.86},
    "vegetation": {"precision": 0.90, "recall": 0.92, "f1": 0.91},
    "built_up":   {"precision": 0.83, "recall": 0.81, "f1": 0.82},
    "bare_land":  {"precision": 0.87, "recall": 0.89, "f1": 0.88}
  }
}

##Git Policy
✅ config.yaml, metadata.json, metrics.json, logs/*.log, README.md, figures/* are committed

❌ outputs/*.pkl, outputs/*.joblib, outputs/*.h5 are gitignored (large files)

❌ Temporary files (tmp/, *.tmp, *.bak) are gitignored

##Naming Examples
Experiment	Folder
RF with NDVI only	2026-10-15_rf_ndvi_seed42/
SVM with all 10 features	2026-10-16_svm_all-features_seed42/
XGBoost without Water_Mask	2026-10-17_xgb_no-water-mask_seed42/
Ablation - bands only	2026-10-18_rf_bands-only_seed42/
See Also
docs/tasks/T07_Sample_Extraction.md — Dataset

docs/tasks/T09_Baseline_Models.md — First experiments

docs/T03_Validation_Protocol.md — CV and split rules
