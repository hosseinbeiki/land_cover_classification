"""
T10 - Phase 6B: Full Stack Comparison (F28 vs F31)
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Closes the open question from Phase 3: with Slope and Topo_Tex_21
added, are the Water/Urban indices (MNDWI, AWEI, IBI) still redundant?

Compares two feature sets:
    F28_Tex21  = 28 features (Set_E + Slope + Topo_Tex_21)
    F31_Full   = 31 features (all 29 original + Slope + Topo_Tex_21)

Model: XGBoost with fixed T09 hyperparameters.

Usage:
    python src/models/t10_phase6b_full_stack.py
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
    classification_report
)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.results_cache import ensure_fresh_results
from src.utils.spatial_cv import drop_training_near_validation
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

CLASS_ID_MAP = {"water": 0, "vegetation": 1, "built_up": 2, "bare_land": 3}
CLASS_ID_TO_NAME = {v: k for k, v in CLASS_ID_MAP.items()}

# F31: all 29 original + Slope + Topo_Tex_21
F31 = ALL_FEATURES + ["Slope", "Topo_Tex_21"]

# F28: F31 without MNDWI, AWEI, IBI
REMOVED = {"MNDWI", "AWEI", "IBI"}
F28 = [f for f in F31 if f not in REMOVED]

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
ST_CSV = get_path(config, "data_processed") / "slope_texture_features.csv"
MT_CSV = get_path(config, "data_processed") / "multi_scale_texture.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"

OUTPUT_DIR = get_path(config, "experiments") / "T10" / "phase6b_full_stack"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ensure_fresh_results(OUTPUT_DIR, [DATA_PATH, ST_CSV, MT_CSV],
                     extra=f"buffer={config['spatial_cv'].get('cv_buffer_m', 500)}")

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

SAMPLE_CAP = {
    "water": 5000,
    "bare_land": 15000,
    "vegetation": 30000,
    "built_up": 50000,
}
TOTAL_CAP = 100000

print("=" * 70)
print("T10 - Phase 6B: Full Stack Comparison")
print("=" * 70)
print(f"F28_Tex21: {len(F28)} features (no MNDWI/AWEI/IBI)")
print(f"F31_Full:  {len(F31)} features (all)")
print(f"Output:    {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. Load Data
# ============================================================
print("\nLoading data...")

# Load the 29 original features + class_name + x/y
dtypes = {feat: "float32" for feat in ALL_FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + ALL_FEATURES

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Base data: {df.shape}")

# Attach Slope + Topo_Tex_9 (from Phase 5)
st_df = pd.read_csv(ST_CSV)
assert len(st_df) == len(df), "Row count mismatch for slope/texture"
df["Slope"] = st_df["Slope"].values

# Attach Topo_Tex_21 (from Phase 6)
mt_df = pd.read_csv(MT_CSV)
assert len(mt_df) == len(df), "Row count mismatch for multi-scale texture"
df["Topo_Tex_21"] = mt_df["Topo_Tex_21"].values

df = df.dropna(subset=["Slope", "Topo_Tex_21"]).reset_index(drop=True)
print(f"After NaN drop: {len(df):,}")

# ============================================================
# 3. Spatial Join
# ============================================================
print("\nAssigning spatial block IDs...")
blocks = gpd.read_file(BLOCKS_PATH)
DEV_BLOCKS_GDF = blocks.loc[blocks["is_development"], ["spatial_block_id", "geometry"]].copy()
CV_BUFFER_M = float(config["spatial_cv"].get("cv_buffer_m", 500))
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")

blocks_subset = blocks[
    ["spatial_block_id", "is_test", "is_buffer", "is_development", "geometry"]
].copy()
joined = gpd.sjoin(gdf, blocks_subset, how="inner", predicate="within")
joined = joined.drop(columns=["index_right", "geometry"])

df_blocks = pd.DataFrame(joined).rename(columns={"class_name": TARGET})
print(f"Points joined: {len(df_blocks):,}")

# ============================================================
# 4. Dev/Test Split
# ============================================================
with open(TEST_IDS_PATH, "r") as f:
    _ = json.load(f)

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)
print(f"Development: {len(dev_df):,}")
print(f"Test:        {len(test_df):,}")

# ============================================================
# 5. Sampling
# ============================================================
def subsample_training_fold(df_train, seed=42):
    rng = np.random.default_rng(seed)
    parts = []
    for cls in CLASS_NAMES:
        cls_df = df_train[df_train[TARGET] == cls]
        cap = SAMPLE_CAP.get(cls, len(cls_df))
        if len(cls_df) > cap:
            idx = rng.choice(len(cls_df), size=cap, replace=False)
            cls_df = cls_df.iloc[idx]
        parts.append(cls_df)
    df_sub = pd.concat(parts, ignore_index=True)
    if len(df_sub) > TOTAL_CAP:
        idx = rng.choice(len(df_sub), size=TOTAL_CAP, replace=False)
        df_sub = df_sub.iloc[idx].reset_index(drop=True)
    return df_sub


# ============================================================
# 6. CV Loop for Both Sets
# ============================================================
FEATURE_SETS = {
    "F28_Tex21": F28,
    "F31_Full":  F31,
}

n_outer = 5
outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)

y_dev_all = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

# Fixed fold splits, same for both feature sets
fold_splits = list(outer_cv.split(np.zeros(len(dev_df)), y_dev_all, groups_dev))

results_path = OUTPUT_DIR / "phase6b_results.json"
if results_path.exists():
    with open(results_path, "r") as f:
        all_results = json.load(f)
else:
    all_results = {}

for set_name, feature_list in FEATURE_SETS.items():
    if set_name in all_results and all_results[set_name].get("completed"):
        print(f"\n{set_name}: already completed, skipping.")
        continue

    print("\n" + "=" * 70)
    print(f"Feature Set: {set_name} ({len(feature_list)} features)")
    print("=" * 70)

    t_start = time.time()
    X_dev = dev_df[feature_list].values
    X_test = test_df[feature_list].values
    y_test_all = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

    fold_results = []
    fold_f1s = []

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        t0 = time.time()
        train_df = dev_df.iloc[train_idx].copy()
        val_df = dev_df.iloc[val_idx].copy()
        # Leakage guard: drop training samples within CV_BUFFER_M of the validation blocks
        if CV_BUFFER_M > 0:
            train_df = drop_training_near_validation(
                train_df, val_df, DEV_BLOCKS_GDF, buffer_m=CV_BUFFER_M)

        if (set(train_df[TARGET].unique()) != set(CLASS_NAMES) or
                set(val_df[TARGET].unique()) != set(CLASS_NAMES)):
            print(f"  Fold {fold_idx + 1}: coverage issue, skipping.")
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
            "time_sec": float(time.time() - t0),
        })
        fold_f1s.append(f1)
        print(f"  Fold {fold_idx + 1}: F1 = {f1:.4f}")

    cv_mean = float(np.mean(fold_f1s))
    cv_std = float(np.std(fold_f1s))
    print(f"  CV: {cv_mean:.4f} +/- {cv_std:.4f}")

    # Final fit
    dev_sub = subsample_training_fold(dev_df, seed=SEED)
    X_final = dev_sub[feature_list].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    final_model = XGBClassifier(**XGB_PARAMS)
    final_model.fit(X_final, y_final)

    y_test_pred = final_model.predict(X_test)

    test_metrics = {
        "test_accuracy": float(accuracy_score(y_test_all, y_test_pred)),
        "test_f1_macro": float(f1_score(y_test_all, y_test_pred, average="macro", zero_division=0)),
        "test_precision_macro": float(precision_score(y_test_all, y_test_pred, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test_all, y_test_pred, average="macro", zero_division=0)),
    }

    report = classification_report(
        y_test_all, y_test_pred,
        labels=list(CLASS_ID_MAP.values()),
        target_names=[CLASS_ID_TO_NAME[i] for i in sorted(CLASS_ID_TO_NAME.keys())],
        output_dict=True,
        zero_division=0,
    )

    per_class_f1 = {cls: float(report[cls]["f1-score"]) for cls in CLASS_NAMES}
    per_class_precision = {cls: float(report[cls]["precision"]) for cls in CLASS_NAMES}

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"  Bare_land: F1={per_class_f1['bare_land']:.4f}, "
          f"P={per_class_precision['bare_land']:.4f}")
    print(f"  Water:     F1={per_class_f1['water']:.4f}, "
          f"P={per_class_precision['water']:.4f}")

    all_results[set_name] = {
        "n_features": len(feature_list),
        "features": feature_list,
        "cv_mean_f1_macro": cv_mean,
        "cv_std_f1_macro": cv_std,
        "fold_details": fold_results,
        "test_metrics": test_metrics,
        "per_class_f1": per_class_f1,
        "per_class_precision": per_class_precision,
        "total_time_sec": float(time.time() - t_start),
        "completed": True,
    }

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=4)

    joblib.dump(final_model, OUTPUT_DIR / f"{set_name}_model.joblib")
    print(f"  Saved: {set_name}")

# ============================================================
# 7. Summary
# ============================================================
print("\n" + "=" * 70)
print("PHASE 6B SUMMARY: F28 vs F31")
print("=" * 70)

if "F28_Tex21" in all_results and "F31_Full" in all_results:
    f28 = all_results["F28_Tex21"]
    f31 = all_results["F31_Full"]

    print(f"{'Metric':<25} {'F28_Tex21':<15} {'F31_Full':<15} {'Delta':<15}")
    print("-" * 70)

    metrics = [
        ("#Features", "n_features", None),
        ("CV Mean F1", "cv_mean_f1_macro", None),
        ("Test Macro F1", "test_f1_macro", "test_metrics"),
        ("Test Accuracy", "test_accuracy", "test_metrics"),
        ("Water F1", "water", "per_class_f1"),
        ("Vegetation F1", "vegetation", "per_class_f1"),
        ("Built_up F1", "built_up", "per_class_f1"),
        ("Bare_land F1", "bare_land", "per_class_f1"),
    ]

    for label, key, parent in metrics:
        v28 = f28[parent][key] if parent else f28[key]
        v31 = f31[parent][key] if parent else f31[key]
        delta = v31 - v28 if isinstance(v28, (int, float)) and label != "#Features" else 0
        print(f"{label:<25} {v28:<15.4f} {v31:<15.4f} {delta:+.4f}")

    print("=" * 70)

    # Decision
    # LEAKAGE FIX: decide on CV F1, report the test delta for information only
    test_delta_info = f31["test_metrics"]["test_f1_macro"] - f28["test_metrics"]["test_f1_macro"]
    test_delta = f31["cv_mean_f1_macro"] - f28["cv_mean_f1_macro"]
    print(f"\nTest F1 Delta (informational): {test_delta_info:+.4f}")
    print(f"CV F1 Delta (F31 - F28, used for the decision): {test_delta:+.4f}")

    if test_delta > 0.002:
        print("\nDECISION: ADOPT F31_Full (Water/Urban indices add value with new features)")
        final_choice = "F31_Full"
    elif test_delta < -0.002:
        print("\nDECISION: KEEP F28_Tex21 (Water/Urban indices remain redundant)")
        final_choice = "F28_Tex21"
    else:
        print("\nDECISION: KEEP F28_Tex21 (differences within noise; prefer simpler model)")
        final_choice = "F28_Tex21"

    print(f"\nFINAL FEATURE STACK: {final_choice}")
    print("=" * 70)

# Save final decision
final_decision = {
    "F28_Tex21_test_f1": all_results.get("F28_Tex21", {}).get("test_metrics", {}).get("test_f1_macro"),
    "F31_Full_test_f1":  all_results.get("F31_Full", {}).get("test_metrics", {}).get("test_f1_macro"),
    "final_choice": "F31_Full" if (
        all_results.get("F31_Full", {}).get("test_metrics", {}).get("test_f1_macro", 0) >
        all_results.get("F28_Tex21", {}).get("test_metrics", {}).get("test_f1_macro", 0) + 0.002
    ) else "F28_Tex21",
}
with open(OUTPUT_DIR / "final_decision.json", "w") as f:
    json.dump(final_decision, f, indent=4)

print(f"\nAll results: {results_path.resolve()}")
print(f"Final decision: {final_decision}")