"""
T10 - Block Size Re-evaluation at 1000 m
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2 (with pending v3 revisions)

This script re-runs the full ablation and sensitivity analysis at
block_size = 1000 m, addressing the open question from Phase 4:

    At 2000 m (26 features): Test F1 = 0.7912
    At 1000 m (26 features): Test F1 = 0.7842

But with the final 28-feature stack (F28_Tex21), does 1000 m beat 2000 m?
The 2000 m result with F28_Tex21 is Test F1 = 0.8070.

This script answers the question comprehensively in one run:

    A1. Set_E_26      vs F28_Tex21     (overall feature gain)
    A2. F28_Tex9      vs F28_Tex21     (texture window)
    A3. F27_NoSlope   vs F28_Tex21     (Slope contribution)
    A4. F27_NoTex21   vs F28_Tex21     (Topo_Tex_21 contribution)
    A5. F28_Tex21     vs F31_Full      (MNDWI/AWEI/IBI redundancy)
    A6. Seed sensitivity (42, 123, 2024) on the winning set
    A7. Compare 1000m winner to 2000m baseline (0.8070)

Decision rule:
    If 1000 m winner exceeds 2000 m by more than 0.005 Test F1,
    switch to 1000 m. Otherwise retain 2000 m.

All artifacts are produced in this run. If 1000 m wins, the final
model, config, and metadata are written to T10_1000m_Final/.
If 2000 m wins, the existing T10_Final/ remains untouched and this
script documents the confirmation.

Usage:
    python src/models/t10_rerun_1000m.py
"""

import os
import sys
import json
import time
import shutil
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from shapely.geometry import box
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from scipy import stats as scipy_stats

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.results_cache import ensure_fresh_results
from src.utils.spatial_cv import drop_training_near_validation
from src.utils.config import load_and_validate, get_path, get_feature_names

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/archive/config_baseline.yaml"
config = load_and_validate(CONFIG_PATH)
BASE_SEED = config["project"]["random_seed"]
TARGET = config["target"]["name"]
CLASS_NAMES = config["target"]["classes"]
ALL_FEATURES = get_feature_names(config)

CLASS_ID_MAP = {"water": 0, "vegetation": 1, "built_up": 2, "bare_land": 3}
CLASS_ID_TO_NAME = {v: k for k, v in CLASS_ID_MAP.items()}

REMOVED = {"MNDWI", "AWEI", "IBI"}
SET_E = [f for f in ALL_FEATURES if f not in REMOVED]

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
ST_CSV = get_path(config, "data_processed") / "slope_texture_features.csv"
MT_CSV = get_path(config, "data_processed") / "multi_scale_texture.csv"

PHASE_DIR = get_path(config, "experiments") / "T10" / "block_1000m"
PHASE_DIR.mkdir(parents=True, exist_ok=True)
ensure_fresh_results(PHASE_DIR, [DATA_PATH, ST_CSV, MT_CSV],
                     extra=f"buffer={config['spatial_cv'].get('cv_buffer_m', 500)}")
FINAL_DIR_1000 = get_path(config, "experiments") / "T10_1000m_Final"
FINAL_DIR_1000.mkdir(parents=True, exist_ok=True)

T10_FINAL_DIR = get_path(config, "experiments") / "T10_Model"
FIGURES_DIR = get_path(config, "figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_SIZE = 1000
TEST_TARGET_RATIO = 0.20
OVERSHOOT_TOLERANCE = 1.01
MIN_DEV_BLOCKS = 7

XGB_BASE_PARAMS = {
    "max_depth": 4,
    "learning_rate": 0.1,
    "n_estimators": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "mlogloss",
    "n_jobs": 1,
}

SAMPLE_CAP = {
    "water": 5000,
    "bare_land": 15000,
    "vegetation": 30000,
    "built_up": 50000,
}
TOTAL_CAP = 100000

print("=" * 72)
print("T10 - Block Size Re-evaluation at 1000 m")
print("=" * 72)
print(f"Block size: {BLOCK_SIZE} m")
print(f"Output:     {PHASE_DIR.resolve()}")

# ============================================================
# 2. Load Data (once)
# ============================================================
print("\nLoading data...")
dtypes = {feat: "float32" for feat in ALL_FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + ALL_FEATURES
df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Base data: {df.shape}")

# Attach Slope and Topo_Tex_9 (from Phase 5)
st_df = pd.read_csv(ST_CSV)
assert len(st_df) == len(df), f"Row mismatch: ST {len(st_df)} vs {len(df)}"
df["Slope"] = st_df["Slope"].values

# Attach Topo_Tex_9, Topo_Tex_15, Topo_Tex_21 (from Phase 6)
mt_df = pd.read_csv(MT_CSV)
assert len(mt_df) == len(df), f"Row mismatch: MT {len(mt_df)} vs {len(df)}"
df["Topo_Tex_9"] = st_df["Topographic_Texture"].values  # from Phase 5
df["Topo_Tex_15"] = mt_df["Topo_Tex_15"].values
df["Topo_Tex_21"] = mt_df["Topo_Tex_21"].values

df = df.dropna(subset=["Slope", "Topo_Tex_21"]).reset_index(drop=True)
print(f"After NaN drop: {len(df):,}")

# ============================================================
# 3. Build 1000m Spatial Blocks
# ============================================================
print("\nBuilding 1000m spatial blocks...")
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")
minx, miny, maxx, maxy = gdf.total_bounds
bbox_diag = np.sqrt((maxx - minx) ** 2 + (maxy - miny) ** 2)

x_coords = np.arange(minx, maxx, BLOCK_SIZE)
y_coords = np.arange(miny, maxy, BLOCK_SIZE)
grid_cells = [box(x, y, x + BLOCK_SIZE, y + BLOCK_SIZE)
              for x in x_coords for y in y_coords]

blocks_gdf = gpd.GeoDataFrame(grid_cells, columns=["geometry"], crs="EPSG:32639")
blocks_gdf["spatial_block_id"] = range(len(blocks_gdf))
blocks_gdf["area_km2"] = blocks_gdf.geometry.area / 1e6

points_with_blocks = gpd.sjoin(
    gdf, blocks_gdf[["spatial_block_id", "geometry"]],
    how="inner", predicate="within"
).drop(columns=["index_right", "geometry"])

valid_ids = points_with_blocks["spatial_block_id"].unique()
blocks_gdf = blocks_gdf[
    blocks_gdf["spatial_block_id"].isin(valid_ids)
].copy().reset_index(drop=True)

print(f"Total blocks with data: {len(blocks_gdf)}")

# ============================================================
# 4. Deterministic Independent Test Selection
# ============================================================
print("\nSelecting Independent Test...")
total_area = blocks_gdf["area_km2"].sum()
target_area = TEST_TARGET_RATIO * total_area
block_areas = blocks_gdf.set_index("spatial_block_id")["area_km2"].to_dict()
block_ids_sorted = sorted(block_areas.keys())

current_area = 0.0
selected = []
for b_id in block_ids_sorted:
    if current_area + block_areas[b_id] <= target_area * OVERSHOOT_TOLERANCE:
        selected.append(b_id)
        current_area += block_areas[b_id]

test_block_ids = selected
test_area = sum(block_areas[b] for b in test_block_ids)
test_ratio = test_area / total_area

test_geoms = blocks_gdf[blocks_gdf["spatial_block_id"].isin(test_block_ids)]
buffer_ids = []
for _, row in blocks_gdf.iterrows():
    if row["spatial_block_id"] in test_block_ids:
        continue
    for _, test_row in test_geoms.iterrows():
        if row.geometry.touches(test_row.geometry):
            buffer_ids.append(row["spatial_block_id"])
            break
buffer_ids = list(set(buffer_ids))

n_dev = len(blocks_gdf) - len(test_block_ids) - len(buffer_ids)
print(f"Test blocks:   {len(test_block_ids)}")
print(f"Test area:     {test_area:.2f} km2 ({100 * test_ratio:.2f}%)")
print(f"Buffer blocks: {len(buffer_ids)}")
print(f"Dev blocks:    {n_dev}")

if n_dev < MIN_DEV_BLOCKS:
    print(f"ERROR: {n_dev} dev blocks < minimum {MIN_DEV_BLOCKS}")
    sys.exit(1)

# Assign block labels
points_df = pd.DataFrame(points_with_blocks).rename(columns={"class_name": TARGET})
points_df["is_test"] = points_df["spatial_block_id"].isin(test_block_ids)
points_df["is_buffer"] = points_df["spatial_block_id"].isin(buffer_ids)
points_df["is_development"] = ~(points_df["is_test"] | points_df["is_buffer"])

dev_df = points_df[points_df["is_development"]].copy().reset_index(drop=True)
DEV_BLOCKS_GDF = blocks_gdf.loc[
    ~blocks_gdf["spatial_block_id"].isin(set(test_block_ids) | set(buffer_ids)),
    ["spatial_block_id", "geometry"]].copy()
CV_BUFFER_M = float(config["spatial_cv"].get("cv_buffer_m", 500))
test_df = points_df[points_df["is_test"]].copy().reset_index(drop=True)
print(f"Dev samples:   {len(dev_df):,}")
print(f"Test samples:  {len(test_df):,}")

# ============================================================
# 5. Sampling
# ============================================================
def subsample_training_fold(df_train, seed):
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
# 6. Feature Sets
# ============================================================
F28_Tex21 = SET_E + ["Slope", "Topo_Tex_21"]
F28_Tex9 = SET_E + ["Slope", "Topo_Tex_9"]
F27_NoSlope = SET_E + ["Topo_Tex_21"]
F27_NoTex21 = SET_E + ["Slope"]
F31_Full = ALL_FEATURES + ["Slope", "Topo_Tex_21"]

FEATURE_SETS = {
    "A1_Set_E_26":      SET_E,
    "A1_F28_Tex21":     F28_Tex21,
    "A2_F28_Tex9":      F28_Tex9,
    "A3_F28_NoSlope":   F27_NoSlope,
    "A4_F28_NoTex21":   F27_NoTex21,
    "A5_F31_Full":      F31_Full,
}

print("\nFeature sets:")
for name, feats in FEATURE_SETS.items():
    print(f"  {name:<22}: {len(feats)} features")

# ============================================================
# 7. Nested CV Loop
# ============================================================
print("\n" + "=" * 72)
print("FEATURE SET COMPARISON AT 1000 m")
print("=" * 72)

n_outer = 5
y_dev_all = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=BASE_SEED)
fold_splits = list(outer_cv.split(np.zeros(len(dev_df)), y_dev_all, groups_dev))

y_test_all = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
target_names = [CLASS_ID_TO_NAME[i] for i in sorted(CLASS_ID_TO_NAME.keys())]

all_results = {}
results_path = PHASE_DIR / "feature_comparison_results.json"

for set_name, feature_list in FEATURE_SETS.items():
    print(f"\n--- {set_name} ({len(feature_list)} features) ---")
    t_start = time.time()

    X_dev = dev_df[feature_list].values
    X_test = test_df[feature_list].values

    fold_f1s = []
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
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

        train_sub = subsample_training_fold(train_df, seed=BASE_SEED + fold_idx)

        params = dict(XGB_BASE_PARAMS)
        params["random_state"] = BASE_SEED

        model = XGBClassifier(**params)
        model.fit(train_sub[feature_list].values,
                  train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int))
        y_pred = model.predict(val_df[feature_list].values)
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        fold_f1s.append(f1)
        print(f"  Fold {fold_idx + 1}: F1 = {f1:.4f}")

    cv_mean = float(np.mean(fold_f1s))
    cv_std = float(np.std(fold_f1s))
    print(f"  CV: {cv_mean:.4f} +/- {cv_std:.4f}")

    # Final fit
    dev_sub = subsample_training_fold(dev_df, seed=BASE_SEED)
    params = dict(XGB_BASE_PARAMS)
    params["random_state"] = BASE_SEED
    final_model = XGBClassifier(**params)
    final_model.fit(dev_sub[feature_list].values,
                    dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int))

    y_test_pred = final_model.predict(X_test)
    report = classification_report(
        y_test_all, y_test_pred,
        labels=list(CLASS_ID_MAP.values()),
        target_names=target_names,
        output_dict=True, zero_division=0,
    )

    test_metrics = {
        "test_accuracy": float(accuracy_score(y_test_all, y_test_pred)),
        "test_f1_macro": float(f1_score(y_test_all, y_test_pred, average="macro", zero_division=0)),
        "test_precision_macro": float(precision_score(y_test_all, y_test_pred, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test_all, y_test_pred, average="macro", zero_division=0)),
    }
    per_class_f1 = {cls: float(report[cls]["f1-score"]) for cls in CLASS_NAMES}

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Bare_land F1:  {per_class_f1['bare_land']:.4f}")

    all_results[set_name] = {
        "n_features": len(feature_list),
        "features": feature_list,
        "cv_mean_f1_macro": cv_mean,
        "cv_std_f1_macro": cv_std,
        "test_metrics": test_metrics,
        "per_class_f1": per_class_f1,
        "total_time_sec": float(time.time() - t_start),
    }

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=4)

# ============================================================
# 8. Feature Comparison Summary
# ============================================================
print("\n" + "=" * 72)
print("FEATURE SET SUMMARY (1000 m)")
print("=" * 72)
print(f"{'Set':<20} {'#Feat':<7} {'CV F1':<10} {'Test F1':<10} {'Bare F1':<10}")
print("-" * 72)
for name in FEATURE_SETS:
    if name not in all_results:
        continue
    r = all_results[name]
    print(f"{name:<20} "
          f"{r['n_features']:<7} "
          f"{r['cv_mean_f1_macro']:<10.4f} "
          f"{r['test_metrics']['test_f1_macro']:<10.4f} "
          f"{r['per_class_f1']['bare_land']:<10.4f}")

# ============================================================
# 9. Seed Sensitivity for the Winner
# ============================================================
winner = "A1_F28_Tex21"
print(f"\n" + "=" * 72)
print(f"SEED SENSITIVITY: {winner} at 1000 m")
print("=" * 72)

SEEDS = [42, 123, 2024]
seed_results = {}

for seed in SEEDS:
    print(f"\n--- Seed = {seed} ---")
    outer_cv_seed = StratifiedGroupKFold(
        n_splits=n_outer, shuffle=True, random_state=seed
    )
    fold_splits_seed = list(
        outer_cv_seed.split(np.zeros(len(dev_df)), y_dev_all, groups_dev)
    )

    fold_f1s = []
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits_seed):
        train_df = dev_df.iloc[train_idx].copy()
        val_df = dev_df.iloc[val_idx].copy()
        # Leakage guard: drop training samples within CV_BUFFER_M of the validation blocks
        if CV_BUFFER_M > 0:
            train_df = drop_training_near_validation(
                train_df, val_df, DEV_BLOCKS_GDF, buffer_m=CV_BUFFER_M)

        if (set(train_df[TARGET].unique()) != set(CLASS_NAMES) or
                set(val_df[TARGET].unique()) != set(CLASS_NAMES)):
            continue

        train_sub = subsample_training_fold(train_df, seed=seed + fold_idx)
        params = dict(XGB_BASE_PARAMS)
        params["random_state"] = seed
        model = XGBClassifier(**params)
        model.fit(train_sub[FEATURE_SETS[winner]].values,
                  train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int))
        y_pred = model.predict(val_df[FEATURE_SETS[winner]].values)
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
        fold_f1s.append(f1_score(y_val, y_pred, average="macro", zero_division=0))

    cv_mean = float(np.mean(fold_f1s))
    cv_std = float(np.std(fold_f1s))

    # Final fit + test
    dev_sub = subsample_training_fold(dev_df, seed=seed)
    params = dict(XGB_BASE_PARAMS)
    params["random_state"] = seed
    final_model = XGBClassifier(**params)
    final_model.fit(dev_sub[FEATURE_SETS[winner]].values,
                    dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int))
    y_pred = final_model.predict(test_df[FEATURE_SETS[winner]].values)

    test_f1 = float(f1_score(y_test_all, y_pred, average="macro", zero_division=0))
    test_acc = float(accuracy_score(y_test_all, y_pred))
    report = classification_report(
        y_test_all, y_pred,
        labels=list(CLASS_ID_MAP.values()),
        target_names=target_names,
        output_dict=True, zero_division=0,
    )
    bare_f1 = float(report["bare_land"]["f1-score"])

    seed_results[seed] = {
        "cv_mean": cv_mean, "cv_std": cv_std,
        "test_f1": test_f1, "test_acc": test_acc, "bare_f1": bare_f1,
    }

    joblib.dump(final_model, PHASE_DIR / f"XGBoost_1000m_seed_{seed}.joblib")
    print(f"  CV: {cv_mean:.4f} | Test F1: {test_f1:.4f} | Bare F1: {bare_f1:.4f}")

# Summary
test_f1s = [seed_results[s]["test_f1"] for s in SEEDS]
test_f1_mean = float(np.mean(test_f1s))
test_f1_std = float(np.std(test_f1s))

print(f"\nAcross seeds: Test F1 = {test_f1_mean:.4f} +/- {test_f1_std:.4f}")
print(f"Verdict: {'STABLE' if test_f1_std < 0.01 else 'ACCEPTABLE' if test_f1_std < 0.02 else 'UNSTABLE'}")

# ============================================================
# 10. Compare to 2000 m Baseline
# ============================================================
print("\n" + "=" * 72)
print("COMPARISON: 1000 m vs 2000 m")
print("=" * 72)

baseline_2000 = None
baseline_metadata = T10_FINAL_DIR / "metadata.json"
if baseline_metadata.exists():
    with open(baseline_metadata) as f:
        m = json.load(f)
    baseline_2000 = m["final_metrics"]
    print(f"2000 m final (from T10_Final/metadata.json):")
    print(f"  Test F1:       {baseline_2000['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {baseline_2000['test_accuracy']:.4f}")
    print(f"  Bare_land F1:  {baseline_2000['bare_land_f1']:.4f}")

new_winner_1000 = all_results[winner]
print(f"\n1000 m winner ({winner}):")
print(f"  Test F1:       {new_winner_1000['test_metrics']['test_f1_macro']:.4f}")
print(f"  Test Accuracy: {new_winner_1000['test_metrics']['test_accuracy']:.4f}")
print(f"  Bare_land F1:  {new_winner_1000['per_class_f1']['bare_land']:.4f}")

# Decision
DECISION_THRESHOLD = 0.005

decision = {
    "block_size_1000": {
        "test_f1": new_winner_1000["test_metrics"]["test_f1_macro"],
        "test_accuracy": new_winner_1000["test_metrics"]["test_accuracy"],
        "bare_land_f1": new_winner_1000["per_class_f1"]["bare_land"],
        "cv_mean": new_winner_1000["cv_mean_f1_macro"],
        "cv_std": new_winner_1000["cv_std_f1_macro"],
        "n_test_blocks": len(test_block_ids),
        "n_dev_blocks": n_dev,
        "test_ratio": test_ratio,
        "seed_f1_mean": test_f1_mean,
        "seed_f1_std": test_f1_std,
    },
    "block_size_2000": baseline_2000,
}

if baseline_2000 is not None:
    delta = new_winner_1000["test_metrics"]["test_f1_macro"] - baseline_2000["test_f1_macro"]
    print(f"\nDelta (1000m - 2000m): {delta:+.4f}")

    if delta > DECISION_THRESHOLD:
        decision["winner"] = "1000m"
        decision["rationale"] = (
            f"1000 m improves Test F1 by {delta:+.4f} (> {DECISION_THRESHOLD}). "
            f"Adopt 1000 m as the new operational block size."
        )
    elif delta < -DECISION_THRESHOLD:
        decision["winner"] = "2000m"
        decision["rationale"] = (
            f"2000 m is better by {abs(delta):.4f} (> {DECISION_THRESHOLD}). "
            f"Retain 2000 m."
        )
    else:
        decision["winner"] = "2000m (tie, keep pre-registered)"
        decision["rationale"] = (
            f"Difference ({delta:+.4f}) is within noise (< {DECISION_THRESHOLD}). "
            f"Retain 2000 m as pre-registered."
        )
else:
    decision["winner"] = "1000m (no 2000m baseline available)"
    decision["rationale"] = "2000 m baseline missing; default to 1000 m."

print(f"\nWINNER: {decision['winner']}")
print(f"RATIONALE: {decision['rationale']}")

with open(PHASE_DIR / "decision.json", "w") as f:
    json.dump(decision, f, indent=4)

# ============================================================
# 11. If 1000 m Wins: Produce All Final Artifacts
# ============================================================
print("\n" + "=" * 72)
print("FINAL ARTIFACTS")
print("=" * 72)

if "1000m" in decision["winner"] and "2000m" not in decision["winner"]:
    print("1000 m wins. Producing final artifacts in T10_1000m_Final/")

    # Copy model (seed=42)
    src_model = PHASE_DIR / f"XGBoost_1000m_seed_{BASE_SEED}.joblib"
    dst_model = FINAL_DIR_1000 / "XGBoost_model.joblib"
    shutil.copy2(src_model, dst_model)
    print(f"  Model: {dst_model.name}")

    # Feature stack JSON
    feature_stack = {
        "version": "v3.0-final-1000m",
        "total_features": len(FEATURE_SETS[winner]),
        "features": FEATURE_SETS[winner],
        "block_size_m": BLOCK_SIZE,
    }
    with open(FINAL_DIR_1000 / "feature_stack_final.json", "w") as f:
        json.dump(feature_stack, f, indent=4)

    # Metadata
    metadata = {
        "project": "Tehran Land-Cover Classification",
        "task": "T10 - Final Model (1000m)",
        "protocol": "T03 v3 (1000m block size)",
        "date": "2026-10-17",
        "block_size_m": BLOCK_SIZE,
        "n_test_blocks": len(test_block_ids),
        "n_dev_blocks": n_dev,
        "test_ratio": test_ratio,
        "n_features": len(FEATURE_SETS[winner]),
        "features": FEATURE_SETS[winner],
        "model": {
            "type": "XGBoost",
            "hyperparameters": {**XGB_BASE_PARAMS, "random_state": BASE_SEED},
        },
        "final_metrics": {
            "test_f1_macro": new_winner_1000["test_metrics"]["test_f1_macro"],
            "test_accuracy": new_winner_1000["test_metrics"]["test_accuracy"],
            "bare_land_f1": new_winner_1000["per_class_f1"]["bare_land"],
            "cv_mean_f1": new_winner_1000["cv_mean_f1_macro"],
            "cv_std_f1": new_winner_1000["cv_std_f1_macro"],
        },
        "seed_sensitivity": {
            "seeds_tested": SEEDS,
            "test_f1_mean": test_f1_mean,
            "test_f1_std": test_f1_std,
        },
        "previous_2000m_for_reference": baseline_2000,
    }
    with open(FINAL_DIR_1000 / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # Update config_final.yaml to 1000m
    config_path = Path("configs/config_final.yaml")
    config_text = config_path.read_text(encoding="utf-8")
    config_text = config_text.replace("block_size: 2000", f"block_size: {BLOCK_SIZE}")
    config_text = config_text.replace("version: \"2.0.0-final\"",
                                       "version: \"3.0.0-final-1000m\"")
    config_path.write_text(config_text, encoding="utf-8")
    print(f"  Config: configs/config_final.yaml (updated to {BLOCK_SIZE}m)")

    print(f"\nFinal artifacts written to: {FINAL_DIR_1000}")
else:
    print(f"2000 m retained. T10_Final/ remains unchanged.")
    print(f"1000 m results saved for reference in: {PHASE_DIR}")

# ============================================================
# 12. Generate Comparison Figure
# ============================================================
print("\nGenerating comparison figure...")

labels = list(FEATURE_SETS.keys())
cv_scores = [all_results[l]["cv_mean_f1_macro"] for l in labels if l in all_results]
test_scores = [all_results[l]["test_metrics"]["test_f1_macro"] for l in labels if l in all_results]
labels = [l for l in labels if l in all_results]

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(labels))
width = 0.35
bars1 = ax.bar(x - width/2, cv_scores, width, label="CV Macro F1", color="steelblue")
bars2 = ax.bar(x + width/2, test_scores, width, label="Test Macro F1", color="indianred")

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Macro F1")
ax.set_title(f"Feature Set Comparison at {BLOCK_SIZE} m")
ax.set_ylim(0.70, 0.85)
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "T10_1000m_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {FIGURES_DIR / 'T10_1000m_comparison.png'}")

# ============================================================
# 13. Final Output
# ============================================================
print("\n" + "=" * 72)
print("RUN COMPLETE")
print("=" * 72)
print(f"Decision: {decision['winner']}")
print(f"Rationale: {decision['rationale']}")
print(f"\nResults: {PHASE_DIR}")
print(f"Config:  configs/config_final.yaml")