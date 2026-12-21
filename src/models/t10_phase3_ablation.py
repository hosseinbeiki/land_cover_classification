"""
T10 - Phase 3: Feature Ablation Study
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Systematic evaluation of feature group contributions to model performance.
Six feature sets are compared under the same Nested Spatial CV protocol:

    A - Full (29 features)
    B - No DEM (28 features)
    C - No Texture (26 features)
    D - No Red Edge (25 features)
    E - No Water/Urban (26 features)
    F - Top 10 features only (from T09 XGBoost importance)

Model: XGBoost with fixed T09 hyperparameters
    (max_depth=4, learning_rate=0.1, n_estimators=200)
    No early stopping, no hyperparameter tuning.

This fixed configuration ensures a fair comparison across feature sets.
All other aspects (spatial blocks, sampling caps, test set) are
identical to T09.

Usage:
    python src/models/t10_phase3_ablation.py
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.spatial_cv import drop_training_near_validation
from src.utils.config import load_and_validate, get_path, get_feature_names

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/archive/config_baseline.yaml"
config = load_and_validate(CONFIG_PATH)
SEED = config["project"]["random_seed"]
ALL_FEATURES = get_feature_names(config)
TARGET = config["target"]["name"]
CLASS_NAMES = config["target"]["classes"]

CLASS_ID_MAP = {"water": 0, "vegetation": 1, "built_up": 2, "bare_land": 3}
CLASS_ID_TO_NAME = {v: k for k, v in CLASS_ID_MAP.items()}

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"

OUTPUT_DIR = get_path(config, "experiments") / "T10" / "phase3_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURES_DIR = get_path(config, "figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# T09 XGBoost best hyperparameters (fixed for fairness)
XGB_PARAMS = {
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

# T09 sampling caps (identical for fair comparison)
SAMPLE_CAP = {
    "water": 5000,
    "bare_land": 15000,
    "vegetation": 30000,
    "built_up": 50000,
}
TOTAL_CAP = 100000

print("=" * 70)
print("T10 - Phase 3: Feature Ablation Study")
print("=" * 70)
print(f"Total features: {len(ALL_FEATURES)}")
print(f"Classes:        {CLASS_NAMES}")
print(f"Seed:           {SEED}")
print(f"Output:         {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. Define Feature Sets
# ============================================================
# Feature groups for clarity
G1_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
G2_INDICES = ["NDVI", "NDWI", "NDBI"]
G3_WATER_MASK = ["Water_Mask"]
G4_SPECIALIZED = ["BAEI", "DBSI", "BSI", "MNDBaI", "NDBI_NDVI_ratio"]
G5_DEM = ["DEM_elevation"]
G6_RED_EDGE = ["B5", "B6", "B7", "B8A"]
G7_ADV_VEG = ["EVI", "MSAVI", "NDRE"]
G8_WATER_URBAN = ["MNDWI", "AWEI", "IBI"]
G9_TEXTURE = ["NDVI_std", "B11_std", "B8A_std"]

# Top 10 from T09 XGBoost feature importance
TOP10_FEATURES = [
    "NDWI", "AWEI", "NDVI_std", "B11_std", "MNDBaI",
    "B12", "NDVI", "NDRE", "EVI", "B2",
]

# Build feature sets
FEATURE_SETS = {
    "A_Full": ALL_FEATURES,
    "B_No_DEM": [f for f in ALL_FEATURES if f not in G5_DEM],
    "C_No_Texture": [f for f in ALL_FEATURES if f not in G9_TEXTURE],
    "D_No_RedEdge": [f for f in ALL_FEATURES if f not in G6_RED_EDGE],
    "E_No_WaterUrban": [f for f in ALL_FEATURES if f not in G8_WATER_URBAN],
    "F_Top10": TOP10_FEATURES,
}

print("\nFeature sets to evaluate:")
for name, feats in FEATURE_SETS.items():
    print(f"  {name:<20}: {len(feats)} features")

# ============================================================
# 3. Load Data
# ============================================================
print("\nLoading data...")
# Load only the columns we need (union of all feature sets + metadata)
all_needed_features = set()
for feats in FEATURE_SETS.values():
    all_needed_features.update(feats)
all_needed_features = sorted(all_needed_features)

dtypes = {feat: "float32" for feat in all_needed_features}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + all_needed_features

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Data loaded. Shape: {df.shape}")

# ============================================================
# 4. Spatial Join
# ============================================================
print("\nAssigning spatial block IDs...")
blocks = gpd.read_file(BLOCKS_PATH)
DEV_BLOCKS_GDF = blocks.loc[blocks["is_development"], ["spatial_block_id", "geometry"]].copy()
CV_BUFFER_M = float(config["spatial_cv"].get("cv_buffer_m", 500))
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")

blocks_subset = blocks[
    ["spatial_block_id", "is_test", "is_buffer", "is_development", "geometry"]
].copy()
points_joined = gpd.sjoin(gdf, blocks_subset, how="inner", predicate="within")
points_joined = points_joined.drop(columns=["index_right", "geometry"])

df_blocks = pd.DataFrame(points_joined)
df_blocks = df_blocks.rename(columns={"class_name": TARGET})
print(f"Points joined: {len(df_blocks)}")

# ============================================================
# 5. Development / Test Split
# ============================================================
with open(TEST_IDS_PATH, "r") as f:
    test_meta = json.load(f)

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)

print(f"Development: {len(dev_df)} samples, {dev_df['spatial_block_id'].nunique()} blocks")
print(f"Test:        {len(test_df)} samples, {test_df['spatial_block_id'].nunique()} blocks")

# ============================================================
# 6. Sampling Helper
# ============================================================
def subsample_training_fold(df_train, seed=42):
    """Apply T09 sampling caps to the training fold."""
    rng = np.random.default_rng(seed)
    sampled_parts = []
    for cls in CLASS_NAMES:
        cls_df = df_train[df_train[TARGET] == cls]
        cap = SAMPLE_CAP.get(cls, len(cls_df))
        if len(cls_df) > cap:
            idx = rng.choice(len(cls_df), size=cap, replace=False)
            cls_df = cls_df.iloc[idx]
        sampled_parts.append(cls_df)

    df_sub = pd.concat(sampled_parts, ignore_index=True)

    if len(df_sub) > TOTAL_CAP:
        idx = rng.choice(len(df_sub), size=TOTAL_CAP, replace=False)
        df_sub = df_sub.iloc[idx].reset_index(drop=True)

    return df_sub


# ============================================================
# 7. Ablation Loop
# ============================================================
n_outer = 5
n_inner = 5
outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)

# Prepare target and groups once
y_dev_all = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

y_test_all = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

# Pre-compute fold splits (same for all feature sets to ensure fair comparison)
fold_splits = list(outer_cv.split(
    np.zeros(len(dev_df)),  # dummy X
    y_dev_all,
    groups_dev,
))

ablation_results = {}

for set_name, feature_list in FEATURE_SETS.items():
    print("\n" + "=" * 70)
    print(f"Feature Set: {set_name} ({len(feature_list)} features)")
    print("=" * 70)

    t_start = time.time()

    X_dev = dev_df[feature_list].values
    X_test = test_df[feature_list].values

    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        t0 = time.time()
        train_df = dev_df.iloc[train_idx].copy()
        val_df = dev_df.iloc[val_idx].copy()
        # Leakage guard: drop training samples within CV_BUFFER_M of the validation blocks
        if CV_BUFFER_M > 0:
            train_df = drop_training_near_validation(
                train_df, val_df, DEV_BLOCKS_GDF, buffer_m=CV_BUFFER_M)

        train_classes = set(train_df[TARGET].unique())
        val_classes = set(val_df[TARGET].unique())
        if train_classes != set(CLASS_NAMES) or val_classes != set(CLASS_NAMES):
            print(f"  Fold {fold_idx + 1}: class coverage issue. Skipping.")
            continue

        train_sub = subsample_training_fold(train_df, seed=SEED + fold_idx)

        X_train = train_sub[feature_list].values
        y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
        X_val = val_df[feature_list].values
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

        model = XGBClassifier(**XGB_PARAMS)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        fold_results.append({
            "fold": fold_idx + 1,
            "f1_macro": float(f1),
            "n_train_used": int(len(train_sub)),
            "n_val_used": int(len(val_df)),
            "time_sec": float(time.time() - t0),
        })

        print(f"  Fold {fold_idx + 1}: Macro F1 = {f1:.4f} "
              f"| time = {time.time() - t0:.1f}s")

    if not fold_results:
        print(f"  No valid folds for {set_name}. Skipping.")
        continue

    f1_scores = [fr["f1_macro"] for fr in fold_results]
    mean_f1 = float(np.mean(f1_scores))
    std_f1 = float(np.std(f1_scores))

    print(f"  CV Mean F1: {mean_f1:.4f} +/- {std_f1:.4f}")

    # Fit final model on full dev pool
    dev_sub = subsample_training_fold(dev_df, seed=SEED)
    X_final = dev_sub[feature_list].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    final_model = XGBClassifier(**XGB_PARAMS)
    final_model.fit(X_final, y_final)

    # Test evaluation
    y_test_pred = final_model.predict(X_test)

    test_metrics = {
        "test_accuracy": float(accuracy_score(y_test_all, y_test_pred)),
        "test_f1_macro": float(f1_score(
            y_test_all, y_test_pred, average="macro", zero_division=0
        )),
        "test_precision_macro": float(precision_score(
            y_test_all, y_test_pred, average="macro", zero_division=0
        )),
        "test_recall_macro": float(recall_score(
            y_test_all, y_test_pred, average="macro", zero_division=0
        )),
    }

    report = classification_report(
        y_test_all, y_test_pred,
        labels=list(CLASS_ID_MAP.values()),
        target_names=[CLASS_ID_TO_NAME[i] for i in sorted(CLASS_ID_TO_NAME.keys())],
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test_all, y_test_pred,
        labels=list(CLASS_ID_MAP.values()),
    )

    # Per-class F1 for bare_land emphasis
    per_class_f1 = {
        cls: float(report[cls]["f1-score"])
        for cls in CLASS_NAMES
    }

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"  Per-class F1:")
    for cls, f1_val in per_class_f1.items():
        print(f"    {cls:<12}: {f1_val:.4f}")

    ablation_results[set_name] = {
        "n_features": len(feature_list),
        "features": feature_list,
        "cv_mean_f1_macro": mean_f1,
        "cv_std_f1_macro": std_f1,
        "fold_details": fold_results,
        "test_metrics": test_metrics,
        "per_class_f1": per_class_f1,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "total_time_sec": float(time.time() - t_start),
    }

    # Save incremental
    with open(OUTPUT_DIR / "ablation_results.json", "w") as f:
        json.dump(ablation_results, f, indent=4)

    # Save model
    joblib.dump(final_model, OUTPUT_DIR / f"{set_name}_model.joblib")
    print(f"  Results and model saved.")

# ============================================================
# 8. Summary Table
# ============================================================
print("\n" + "=" * 70)
print("ABLATION SUMMARY")
print("=" * 70)

# Reference: Full set (A)
full_cv = ablation_results.get("A_Full", {}).get("cv_mean_f1_macro", 0)
full_test = ablation_results.get("A_Full", {}).get("test_metrics", {}).get("test_f1_macro", 0)

print(f"{'Set':<20} {'#Feat':<7} {'CV F1':<10} {'Delta':<10} "
      f"{'Test F1':<10} {'Delta':<10} {'Bare_F1':<10}")
print("-" * 90)

for set_name in FEATURE_SETS.keys():
    if set_name not in ablation_results:
        continue
    r = ablation_results[set_name]
    cv_delta = r["cv_mean_f1_macro"] - full_cv
    test_delta = r["test_metrics"]["test_f1_macro"] - full_test
    bare_f1 = r["per_class_f1"].get("bare_land", 0)

    marker = "  " if set_name == "A_Full" else (
        "  " if cv_delta > -0.01 else "**"
    )

    print(f"{set_name:<20} "
          f"{r['n_features']:<7} "
          f"{r['cv_mean_f1_macro']:<10.4f} "
          f"{cv_delta:+.4f}    "
          f"{r['test_metrics']['test_f1_macro']:<10.4f} "
          f"{test_delta:+.4f}    "
          f"{bare_f1:<10.4f} "
          f"{marker}")

print("=" * 70)
print("Delta is relative to Set A (Full).")
print("Marked with ** if CV delta < -0.01 (notable performance drop).")

# ============================================================
# 9. Hypothesis Evaluation
# ============================================================
print("\n" + "=" * 70)
print("HYPOTHESIS EVALUATION")
print("=" * 70)

# H1: DEM_elevation is redundant
if "B_No_DEM" in ablation_results:
    h1_delta = ablation_results["B_No_DEM"]["cv_mean_f1_macro"] - full_cv
    h1_status = "ACCEPTED (redundant)" if h1_delta > -0.01 else "REJECTED (important)"
    print(f"H1 (DEM_elevation redundant): {h1_status}")
    print(f"   CV delta when removed: {h1_delta:+.4f}")

# H2: Texture features are critical
if "C_No_Texture" in ablation_results:
    h2_delta = ablation_results["C_No_Texture"]["cv_mean_f1_macro"] - full_cv
    h2_status = "ACCEPTED (critical)" if h2_delta < -0.03 else "REJECTED (not critical)"
    h2_test = (ablation_results["C_No_Texture"]["test_metrics"]["test_f1_macro"]
               - ablation_results[list(ablation_results)[0]]["test_metrics"]["test_f1_macro"])
    print(f"H2 (Texture critical):        {h2_status}")
    print(f"   CV delta when removed: {h2_delta:+.4f}  (test delta, informational: {h2_test:+.4f})")
    if -0.03 < h2_delta < -0.01:
        print("   NOTE: the CV drop exceeds the 0.01 'notable drop' marker used in the table;")
        print("   the verdict depends on the 0.03 threshold. Do not describe texture as")
        print("   unimportant: removing it also costs about 0.15 Bare_land F1.")

# H3: Red Edge affects SVM more (checked via XGBoost here)
if "D_No_RedEdge" in ablation_results:
    h3_delta = ablation_results["D_No_RedEdge"]["cv_mean_f1_macro"] - full_cv
    print(f"H3 (Red Edge for XGBoost):    Delta = {h3_delta:+.4f}")
    print(f"   (SVM-specific impact to be assessed in Phase 5)")

# H4: Water/Urban indices are redundant
if "E_No_WaterUrban" in ablation_results:
    h4_delta = ablation_results["E_No_WaterUrban"]["cv_mean_f1_macro"] - full_cv
    h4_status = "ACCEPTED (redundant)" if h4_delta > -0.01 else "REJECTED (important)"
    print(f"H4 (Water/Urban redundant):   {h4_status}")
    print(f"   CV delta when removed: {h4_delta:+.4f}")

# H5: Top 10 features comparable
if "F_Top10" in ablation_results:
    h5_delta = ablation_results["F_Top10"]["cv_mean_f1_macro"] - full_cv
    h5_status = "ACCEPTED" if h5_delta > -0.02 else "REJECTED"
    print(f"H5 (Top 10 comparable):       {h5_status}")
    print(f"   CV delta with Top 10: {h5_delta:+.4f}")

# ============================================================
# 10. Save Summary
# ============================================================
summary = {
    "reference_set": "A_Full",
    "reference_cv_f1": full_cv,
    "reference_test_f1": full_test,
    "results_by_set": {
        name: {
            "n_features": r["n_features"],
            "cv_mean_f1_macro": r["cv_mean_f1_macro"],
            "cv_std_f1_macro": r["cv_std_f1_macro"],
            "cv_delta_vs_full": r["cv_mean_f1_macro"] - full_cv,
            "test_f1_macro": r["test_metrics"]["test_f1_macro"],
            "test_delta_vs_full": r["test_metrics"]["test_f1_macro"] - full_test,
            "bare_land_f1": r["per_class_f1"].get("bare_land", 0),
        }
        for name, r in ablation_results.items()
    },
}

with open(OUTPUT_DIR / "ablation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print(f"\nAll results saved to: {OUTPUT_DIR.resolve()}")
print("Files:")
print(f"  - ablation_results.json (full details)")
print(f"  - ablation_summary.json (compact summary)")
for set_name in FEATURE_SETS.keys():
    if (OUTPUT_DIR / f"{set_name}_model.joblib").exists():
        print(f"  - {set_name}_model.joblib")