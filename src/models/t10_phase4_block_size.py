"""
T10 - Phase 4: Block Size Sensitivity Analysis
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Evaluates how block size affects model performance under the same
Nested Spatial CV protocol as T09. For each candidate block size:

    1. Spatial blocks are rebuilt from scratch.
    2. The Independent Test is deterministically selected (20% area target).
    3. The buffer zone is applied.
    4. Structural minimum (>= 7 dev blocks) and class coverage are verified.
    5. Nested CV is run with the final feature stack from Phase 3
       (26 features, Set E: no MNDWI/AWEI/IBI).
    6. The final model is fit on the Development Pool and evaluated once
       on the newly-locked Independent Test.

Model: XGBoost with fixed T09 parameters
    (max_depth=4, learning_rate=0.1, n_estimators=200)
    No early stopping, no hyperparameter tuning.

Usage:
    python src/models/t10_phase4_block_size.py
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
from shapely.geometry import box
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

# Final feature stack from Phase 3 (Set E: no MNDWI, AWEI, IBI)
REMOVED_FEATURES = {"MNDWI", "AWEI", "IBI"}
FEATURES = [f for f in ALL_FEATURES if f not in REMOVED_FEATURES]

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
OUTPUT_DIR = get_path(config, "experiments") / "T10" / "phase4_block_size"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ensure_fresh_results(OUTPUT_DIR, [DATA_PATH],
                     extra=f"buffer={config['spatial_cv'].get('cv_buffer_m', 500)}")

# T09 XGBoost best hyperparameters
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

# Sampling caps (same as T09)
SAMPLE_CAP = {
    "water": 5000,
    "bare_land": 15000,
    "vegetation": 30000,
    "built_up": 50000,
}
TOTAL_CAP = 100000

# Block sizes to test
BLOCK_SIZES = [1000, 2000, 3000, 5000]

# T03 v1.2 constraints
TEST_TARGET_RATIO = 0.20
TEST_AREA_TOLERANCE = 0.01
OVERSHOOT_TOLERANCE = 1.01
MIN_DEV_BLOCKS = 7

print("=" * 70)
print("T10 - Phase 4: Block Size Sensitivity Analysis")
print("=" * 70)
print(f"Features ({len(FEATURES)}): {FEATURES}")
print(f"Classes:    {CLASS_NAMES}")
print(f"Seed:       {SEED}")
print(f"Block sizes: {BLOCK_SIZES}")
print(f"Output:     {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. Load Data (once, reused for all block sizes)
# ============================================================
print("\nLoading data...")
dtypes = {feat: "float32" for feat in FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + FEATURES

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Data loaded. Shape: {df.shape}")

gdf_all = gpd.GeoDataFrame(
    df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639"
)

minx, miny, maxx, maxy = gdf_all.total_bounds
bbox_diag = np.sqrt((maxx - minx) ** 2 + (maxy - miny) ** 2)
print(f"Study area bounds: X[{minx:.0f}, {maxx:.0f}] Y[{miny:.0f}, {maxy:.0f}]")
print(f"BBox diagonal: {bbox_diag:.0f} m")


# ============================================================
# 3. Helper Functions
# ============================================================
def build_blocks(block_size, gdf_points):
    """
    Build a regular grid of spatial blocks at the given size, and assign
    each point to its containing block.
    Returns (blocks_gdf, points_with_block_id).
    """
    x_coords = np.arange(minx, maxx, block_size)
    y_coords = np.arange(miny, maxy, block_size)

    grid_cells = []
    for x in x_coords:
        for y in y_coords:
            grid_cells.append(box(x, y, x + block_size, y + block_size))

    blocks_gdf = gpd.GeoDataFrame(grid_cells, columns=["geometry"], crs="EPSG:32639")
    blocks_gdf["spatial_block_id"] = range(len(blocks_gdf))
    blocks_gdf["area_km2"] = blocks_gdf.geometry.area / 1e6

    # Spatial join
    points_with_blocks = gpd.sjoin(
        gdf_points,
        blocks_gdf[["spatial_block_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    points_with_blocks = points_with_blocks.drop(
        columns=["index_right", "geometry"]
    )

    # Keep only blocks that contain at least one point
    valid_ids = points_with_blocks["spatial_block_id"].unique()
    blocks_gdf = blocks_gdf[
        blocks_gdf["spatial_block_id"].isin(valid_ids)
    ].copy().reset_index(drop=True)

    return blocks_gdf, pd.DataFrame(points_with_blocks)


def select_independent_test(blocks_gdf, block_size):
    """
    Deterministically select the Independent Test blocks following the
    T03 v1.2 rule:
        1. Greedy fill up to 20% area with 1% overshoot tolerance.
        2. Smaller block sizes yield more blocks; larger sizes yield fewer.
    Returns:
        (test_block_ids, buffer_block_ids, test_metrics_dict)
        or None if infeasible.
    """
    total_area = blocks_gdf["area_km2"].sum()
    target_area = TEST_TARGET_RATIO * total_area

    block_areas = blocks_gdf.set_index("spatial_block_id")["area_km2"].to_dict()
    block_ids_sorted = sorted(block_areas.keys())

    # Greedy fill in deterministic order
    current_area = 0.0
    selected = []
    for b_id in block_ids_sorted:
        if current_area + block_areas[b_id] <= target_area * OVERSHOOT_TOLERANCE:
            selected.append(b_id)
            current_area += block_areas[b_id]

    if not selected:
        return None

    test_block_ids = selected
    test_area = sum(block_areas[b] for b in test_block_ids)
    test_ratio = test_area / total_area

    # Buffer: blocks directly adjacent to test blocks
    test_geoms = blocks_gdf[
        blocks_gdf["spatial_block_id"].isin(test_block_ids)
    ]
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

    # Compute coverage score
    centroids = list(
        blocks_gdf.set_index("spatial_block_id")
        .loc[test_block_ids, "geometry"]
        .centroid
    )
    if len(centroids) > 1:
        dists = [
            c1.distance(c2)
            for i, c1 in enumerate(centroids)
            for c2 in centroids[i + 1:]
        ]
        coverage = float(np.mean(dists)) / bbox_diag
    else:
        coverage = 0.0

    info = {
        "total_area_km2": float(total_area),
        "test_area_km2": float(test_area),
        "test_area_ratio": float(test_ratio),
        "n_test_blocks": len(test_block_ids),
        "n_buffer_blocks": len(buffer_ids),
        "n_dev_blocks": int(n_dev),
        "spatial_coverage_score": coverage,
        "test_block_ids": test_block_ids,
        "buffer_block_ids": buffer_ids,
    }

    # Verify structural minimum
    if n_dev < MIN_DEV_BLOCKS:
        info["infeasible_reason"] = (
            f"n_dev_blocks={n_dev} < minimum={MIN_DEV_BLOCKS}"
        )
        return None, info

    # Verify area tolerance
    if abs(test_ratio - TEST_TARGET_RATIO) > TEST_AREA_TOLERANCE:
        # Allow it but record a warning
        info["area_warning"] = (
            f"test_ratio={test_ratio:.4f} outside tolerance "
            f"({TEST_TARGET_RATIO} +/- {TEST_AREA_TOLERANCE})"
        )

    return test_block_ids, buffer_ids, info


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
# 4. Main Loop Over Block Sizes
# ============================================================
results_path = OUTPUT_DIR / "block_size_results.json"
if results_path.exists():
    with open(results_path, "r") as f:
        all_results = json.load(f)
    print(f"\nLoaded existing results: {list(all_results.keys())}")
else:
    all_results = {}

n_outer = 5
n_inner = 5

for block_size in BLOCK_SIZES:
    key = f"block_{block_size}m"
    if key in all_results and all_results[key].get("completed"):
        print(f"\n{key}: already completed, skipping.")
        continue

    print("\n" + "=" * 70)
    print(f"Block size: {block_size} m")
    print("=" * 70)

    t_block_start = time.time()

    # 4a. Build blocks
    print("Building blocks...")
    blocks_gdf, points_df = build_blocks(block_size, gdf_all)
    points_df = points_df.rename(columns={"class_name": TARGET})
    print(f"  Total blocks with data: {len(blocks_gdf)}")

    # 4b. Select Independent Test
    print("Selecting Independent Test...")
    test_selection = select_independent_test(blocks_gdf, block_size)

    if test_selection is None:
        test_block_ids, buffer_ids, info = test_selection  # tuple (None, info)
        print(f"  INFEASIBLE: {info.get('infeasible_reason')}")
        all_results[key] = {
            "block_size": block_size,
            "completed": False,
            "infeasible": True,
            "info": info,
        }
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=4)
        continue

    test_block_ids, buffer_ids, info = test_selection
    print(f"  Test blocks: {info['n_test_blocks']}")
    print(f"  Test area:   {info['test_area_km2']:.2f} km2 "
          f"({100 * info['test_area_ratio']:.2f}%)")
    print(f"  Buffer:      {info['n_buffer_blocks']} blocks")
    print(f"  Dev blocks:  {info['n_dev_blocks']}")

    # 4c. Assign labels: test / buffer / development
    points_df["is_test"] = points_df["spatial_block_id"].isin(test_block_ids)
    points_df["is_buffer"] = points_df["spatial_block_id"].isin(buffer_ids)
    points_df["is_development"] = ~(
        points_df["is_test"] | points_df["is_buffer"]
    )

    dev_df = points_df[points_df["is_development"]].copy().reset_index(drop=True)
    DEV_BLOCKS_GDF = blocks_gdf.loc[
        ~blocks_gdf["spatial_block_id"].isin(set(test_block_ids) | set(buffer_ids)),
        ["spatial_block_id", "geometry"]].copy()
    CV_BUFFER_M = float(config["spatial_cv"].get("cv_buffer_m", 500))
    test_df = points_df[points_df["is_test"]].copy().reset_index(drop=True)

    print(f"  Development samples: {len(dev_df)}")
    print(f"  Test samples:        {len(test_df)}")

    # 4d. Check class coverage in dev and test
    dev_classes = set(dev_df[TARGET].unique())
    test_classes = set(test_df[TARGET].unique())

    if dev_classes != set(CLASS_NAMES) or test_classes != set(CLASS_NAMES):
        print(f"  INFEASIBLE: class coverage issue.")
        print(f"    Dev classes:  {dev_classes}")
        print(f"    Test classes: {test_classes}")
        info["infeasible_reason"] = (
            f"Class coverage issue. Dev: {sorted(dev_classes)}, "
            f"Test: {sorted(test_classes)}"
        )
        all_results[key] = {
            "block_size": block_size,
            "completed": False,
            "infeasible": True,
            "info": info,
        }
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=4)
        continue

    # 4e. Nested CV
    print("\nRunning Nested Spatial CV...")
    X_dev = dev_df[FEATURES].values
    y_dev = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
    groups_dev = dev_df["spatial_block_id"].values

    outer_cv = StratifiedGroupKFold(
        n_splits=n_outer, shuffle=True, random_state=SEED
    )

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(
        outer_cv.split(X_dev, y_dev, groups_dev)
    ):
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

        X_train = train_sub[FEATURES].values
        y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
        X_val = val_df[FEATURES].values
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
              f"(time = {time.time() - t0:.1f}s)")

    if not fold_results:
        print("  No valid folds. Skipping.")
        continue

    cv_scores = [fr["f1_macro"] for fr in fold_results]
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))
    print(f"  CV Macro F1: {cv_mean:.4f} +/- {cv_std:.4f}")

    # 4f. Final model fit + Test evaluation
    print("\nFitting final model and evaluating on test...")
    dev_sub = subsample_training_fold(dev_df, seed=SEED)
    X_final = dev_sub[FEATURES].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    final_model = XGBClassifier(**XGB_PARAMS)
    final_model.fit(X_final, y_final)

    X_test = test_df[FEATURES].values
    y_test = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

    y_test_pred = final_model.predict(X_test)

    test_metrics = {
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "test_f1_macro": float(f1_score(
            y_test, y_test_pred, average="macro", zero_division=0
        )),
        "test_precision_macro": float(precision_score(
            y_test, y_test_pred, average="macro", zero_division=0
        )),
        "test_recall_macro": float(recall_score(
            y_test, y_test_pred, average="macro", zero_division=0
        )),
    }

    report = classification_report(
        y_test, y_test_pred,
        labels=list(CLASS_ID_MAP.values()),
        target_names=[CLASS_ID_TO_NAME[i] for i in sorted(CLASS_ID_TO_NAME.keys())],
        output_dict=True,
        zero_division=0,
    )

    per_class_f1 = {
        cls: float(report[cls]["f1-score"]) for cls in CLASS_NAMES
    }

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"  Per-class F1:")
    for cls, f1_val in per_class_f1.items():
        print(f"    {cls:<12}: {f1_val:.4f}")

    # 4g. Save
    all_results[key] = {
        "block_size": block_size,
        "completed": True,
        "infeasible": False,
        "info": info,
        "cv_mean_f1_macro": cv_mean,
        "cv_std_f1_macro": cv_std,
        "fold_details": fold_results,
        "test_metrics": test_metrics,
        "per_class_f1": per_class_f1,
        "total_time_sec": float(time.time() - t_block_start),
    }

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=4)

    joblib.dump(final_model, OUTPUT_DIR / f"{key}_model.joblib")
    print(f"  Saved: {key}")


# ============================================================
# 5. Comparison Table
# ============================================================
print("\n" + "=" * 70)
print("BLOCK SIZE SENSITIVITY SUMMARY")
print("=" * 70)
print(f"{'Block Size':<12} {'Test Blocks':<13} {'Dev Blocks':<12} "
      f"{'CV F1':<10} {'Test F1':<10} {'Bare_F1':<10}")
print("-" * 80)

for block_size in BLOCK_SIZES:
    key = f"block_{block_size}m"
    if key not in all_results:
        print(f"{block_size:<12} {'N/A':<13} {'N/A':<12} {'N/A':<10} {'N/A':<10} {'N/A':<10}")
        continue

    r = all_results[key]
    if not r.get("completed"):
        reason = r.get("info", {}).get("infeasible_reason", "unknown")
        print(f"{block_size:<12} {'INFEASIBLE: ' + reason}")
        continue

    info = r["info"]
    bare_f1 = r["per_class_f1"].get("bare_land", 0)
    print(f"{block_size:<12} "
          f"{info['n_test_blocks']:<13} "
          f"{info['n_dev_blocks']:<12} "
          f"{r['cv_mean_f1_macro']:<10.4f} "
          f"{r['test_metrics']['test_f1_macro']:<10.4f} "
          f"{bare_f1:<10.4f}")

print("=" * 70)

# ============================================================
# 6. Save Summary
# ============================================================
summary = {
    "block_sizes_tested": BLOCK_SIZES,
    "results_by_size": {
        f"{bs}m": {
            "completed": all_results.get(f"block_{bs}m", {}).get("completed", False),
            "n_test_blocks": all_results.get(f"block_{bs}m", {}).get("info", {}).get("n_test_blocks"),
            "n_dev_blocks": all_results.get(f"block_{bs}m", {}).get("info", {}).get("n_dev_blocks"),
            "cv_mean_f1": all_results.get(f"block_{bs}m", {}).get("cv_mean_f1_macro"),
            "test_f1": all_results.get(f"block_{bs}m", {}).get("test_metrics", {}).get("test_f1_macro"),
            "bare_land_f1": all_results.get(f"block_{bs}m", {}).get("per_class_f1", {}).get("bare_land"),
        }
        for bs in BLOCK_SIZES
    },
}

with open(OUTPUT_DIR / "block_size_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print(f"\nAll results saved to: {OUTPUT_DIR.resolve()}")
print(f"  - block_size_results.json (full)")
print(f"  - block_size_summary.json (compact)")
