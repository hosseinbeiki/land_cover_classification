"""
T10 - Phase 6C: Slope ablation at 2000 m (F28_Tex21 vs the same stack without Slope)
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Goal: Improve bare_land F1, which is the weakest class in the
current feature stack (F1 = 0.5120).

Strategy: Multi-scale texture analysis. Phase 5 showed that adding
topographic texture (9x9 on DEM, equivalent to 90m footprint) improved
bare_land F1 by +0.0251. This phase tests whether larger windows
(15x15 = 150m, 21x21 = 210m) provide additional improvement by
capturing broader geomorphological context (e.g., dry riverbeds,
hillslopes, construction sites).

Feature sets tested (all at block_size=2000m):
    F_28        = 28 features (Set_E + Slope + Topo_Tex_9)  [Phase 5 baseline]
    F_28+9      = already have 9x9, no change
    F_28+15     = replace Topo_Tex_9 with Topo_Tex_15 (28 features)
    F_28+21     = replace Topo_Tex_9 with Topo_Tex_21 (28 features)
    F_28+multi  = keep all (9+15+21) = 30 features

Model: XGBoost with fixed T09 hyperparameters.

Usage:
    python src/models/t10_phase6_bareland.py
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from pathlib import Path
from scipy.ndimage import uniform_filter, distance_transform_edt
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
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

# Current 28-feature stack from Phase 5
SET_28 = (
    [f for f in ALL_FEATURES if f not in {"MNDWI", "AWEI", "IBI"}]
    + ["Slope", "Topographic_Texture"]
)

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"
DEM_PATH = get_path(config, "data_interim") / "features" / "DEM_elevation.tif"
MULTI_TEX_CSV = get_path(config, "data_processed") / "multi_scale_texture.csv"

OUTPUT_DIR = get_path(config, "experiments") / "T10" / "phase6c_noslope"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ensure_fresh_results(OUTPUT_DIR, [DATA_PATH, MULTI_TEX_CSV],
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
print("T10 - Phase 6C: Slope ablation at 2000 m (same split, same model)")
print("=" * 70)
print(f"Baseline 28 features: {len(SET_28)}")
print(f"DEM:                  {DEM_PATH}")
print(f"Output:               {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. PART A: Compute multi-scale texture
# ============================================================
if not MULTI_TEX_CSV.exists():
    print("\n" + "-" * 70)
    print("PART A: Computing multi-scale topographic texture")
    print("-" * 70)

    with rasterio.open(DEM_PATH) as src:
        dem = src.read(1).astype(np.float64)
        transform = src.transform
        nodata = src.nodata

    print(f"DEM shape: {dem.shape}")

    if nodata is not None:
        dem = np.where(dem == nodata, np.nan, dem)

    nan_mask = np.isnan(dem)
    if nan_mask.sum() > 0:
        indices = distance_transform_edt(
            nan_mask, return_distances=False, return_indices=True
        )
        dem = dem[tuple(indices)]

    # --- Compute texture at different windows ---
    textures = {}
    for window in [15, 21]:
        print(f"Computing {window}x{window} texture...")
        mean = uniform_filter(dem, size=window, mode="nearest")
        mean_sq = uniform_filter(dem ** 2, size=window, mode="nearest")
        var = np.maximum(mean_sq - mean ** 2, 0)
        tex = np.sqrt(var).astype(np.float32)
        textures[window] = tex
        print(f"  Range: [{tex.min():.4f}, {tex.max():.4f}] m")

    # --- Sample at (x, y) points ---
    print("Sampling at all points...")
    df_xy = pd.read_csv(DATA_PATH, usecols=["x", "y"])
    xs = df_xy["x"].values.astype(np.float64)
    ys = df_xy["y"].values.astype(np.float64)

    inv = ~transform
    cols_f, rows_f = inv * (xs, ys)
    rows = np.clip(np.floor(rows_f).astype(int), 0, dem.shape[0] - 1)
    cols = np.clip(np.floor(cols_f).astype(int), 0, dem.shape[1] - 1)

    df_multi = pd.DataFrame({"x": xs, "y": ys})
    for window, tex in textures.items():
        df_multi[f"Topo_Tex_{window}"] = tex[rows, cols]

    df_multi.to_csv(MULTI_TEX_CSV, index=False)
    print(f"Saved: {MULTI_TEX_CSV.resolve()}")

else:
    print(f"\nMulti-scale texture already computed: {MULTI_TEX_CSV}")

# ============================================================
# 3. Load Data
# ============================================================
print("\n" + "-" * 70)
print("Loading data...")
print("-" * 70)

dtypes = {feat: "float32" for feat in SET_28 if feat not in {"Slope", "Topographic_Texture"}}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + [
    f for f in SET_28 if f not in {"Slope", "Topographic_Texture"}
]

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Base data loaded: {df.shape}")

# Attach Slope + Tex_9 from Phase 5
st_df = pd.read_csv(get_path(config, "data_processed") / "slope_texture_features.csv")
if len(df) == len(st_df) and np.allclose(df["x"].values[:100], st_df["x"].values[:100]):
    df["Slope"] = st_df["Slope"].values
    df["Topographic_Texture"] = st_df["Topographic_Texture"].values
    print("Slope and Topo_Tex_9 attached.")
else:
    print("Merging by (x, y)...")
    df = df.merge(st_df, on=["x", "y"], how="left")

# Attach multi-scale texture
mt_df = pd.read_csv(MULTI_TEX_CSV)
if len(df) == len(mt_df) and np.allclose(df["x"].values[:100], mt_df["x"].values[:100]):
    df["Topo_Tex_15"] = mt_df["Topo_Tex_15"].values
    df["Topo_Tex_21"] = mt_df["Topo_Tex_21"].values
    print("Multi-scale texture attached.")
else:
    df = df.merge(mt_df, on=["x", "y"], how="left")

df = df.dropna(subset=[
    "Slope", "Topographic_Texture", "Topo_Tex_15", "Topo_Tex_21"
]).reset_index(drop=True)
print(f"After NaN drop: {len(df):,}")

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

df_blocks = pd.DataFrame(points_joined).rename(columns={"class_name": TARGET})
print(f"Points joined: {len(df_blocks):,}")

# ============================================================
# 5. Dev/Test Split
# ============================================================
with open(TEST_IDS_PATH, "r") as f:
    test_meta = json.load(f)

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)

print(f"Development: {len(dev_df):,}")
print(f"Test:        {len(test_df):,}")

# ============================================================
# 6. Sampling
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
# 7. Feature Sets
# ============================================================
FEATURE_SETS = {
    # control: must reproduce Phase 6 F28_Tex21 exactly
    "F28_Tex21": [f for f in SET_28 if f != "Topographic_Texture"] + ["Topo_Tex_21"],
    # the ablation: the same stack without Slope (Set_E + Topo_Tex_21)
    "F27_Tex21_NoSlope": [f for f in SET_28 if f not in {"Slope", "Topographic_Texture"}]
                         + ["Topo_Tex_21"],
}

print("\nFeature sets to evaluate:")
for name, feats in FEATURE_SETS.items():
    print(f"  {name:<15}: {len(feats)} features")

# ============================================================
# 8. CV Loop
# ============================================================
n_outer = 5
outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)

y_dev_all = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values
fold_splits = list(outer_cv.split(np.zeros(len(dev_df)), y_dev_all, groups_dev))

results_path = OUTPUT_DIR / "phase6c_results.json"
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
        print(f"  Fold {fold_idx + 1}: F1 = {f1:.4f}")

    if not fold_results:
        continue

    cv_scores = [fr["f1_macro"] for fr in fold_results]
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))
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
    per_class_recall = {cls: float(report[cls]["recall"]) for cls in CLASS_NAMES}

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Bare_land:     F1={per_class_f1['bare_land']:.4f}, "
          f"P={per_class_precision['bare_land']:.4f}, "
          f"R={per_class_recall['bare_land']:.4f}")

    all_results[set_name] = {
        "n_features": len(feature_list),
        "features": feature_list,
        "cv_mean_f1_macro": cv_mean,
        "cv_std_f1_macro": cv_std,
        "fold_details": fold_results,
        "test_metrics": test_metrics,
        "per_class_f1": per_class_f1,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "total_time_sec": float(time.time() - t_start),
        "completed": True,
    }

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=4)

    joblib.dump(final_model, OUTPUT_DIR / f"{set_name}_model.joblib")
    print(f"  Saved: {set_name}")

# ============================================================
# 9. Summary
# ============================================================
print("\n" + "=" * 70)
print("PHASE 6 SUMMARY")
print("=" * 70)

base = all_results.get("F28_Tex21", {})
base_cv = base.get("cv_mean_f1_macro", 0)
base_test = base.get("test_metrics", {}).get("test_f1_macro", 0)
base_bare = base.get("per_class_f1", {}).get("bare_land", 0)

print(f"{'Set':<15} {'#Feat':<7} {'CV F1':<10} {'Delta':<10} "
      f"{'Test F1':<10} {'Delta':<10} {'Bare_F1':<10} {'Delta':<10}")
print("-" * 100)

for set_name in ["F28_Tex21", "F27_Tex21_NoSlope"]:
    if set_name not in all_results:
        continue
    r = all_results[set_name]
    cv_d = r["cv_mean_f1_macro"] - base_cv
    test_d = r["test_metrics"]["test_f1_macro"] - base_test
    bare = r["per_class_f1"].get("bare_land", 0)
    bare_d = bare - base_bare
    print(f"{set_name:<15} "
          f"{r['n_features']:<7} "
          f"{r['cv_mean_f1_macro']:<10.4f} "
          f"{cv_d:+.4f}    "
          f"{r['test_metrics']['test_f1_macro']:<10.4f} "
          f"{test_d:+.4f}    "
          f"{bare:<10.4f} "
          f"{bare_d:+.4f}")

print("=" * 70)

# Interpretation (CV and test deltas are relative to F28_Tex21 = with Slope)
if "F27_Tex21_NoSlope" in all_results and "F28_Tex21" in all_results:
    d_cv = all_results["F28_Tex21"]["cv_mean_f1_macro"] - all_results["F27_Tex21_NoSlope"]["cv_mean_f1_macro"]
    d_te = (all_results["F28_Tex21"]["test_metrics"]["test_f1_macro"]
            - all_results["F27_Tex21_NoSlope"]["test_metrics"]["test_f1_macro"])
    print(f"\nContribution of Slope at 2000 m: CV {d_cv:+.4f}, Test {d_te:+.4f}")
    print("Compare with the 1000 m run (t10_rerun_1000m): the same two sets there.")

print(f"\nAll results: {results_path.resolve()}")
