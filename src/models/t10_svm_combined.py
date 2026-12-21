"""
T10 - Phase 1+2 Combined: SVM Hyperparameter Search and Sample Size Study
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

This script performs two phases in a single run:

    Phase 1: Expanded hyperparameter search (GridSearchCV) at 20,000 samples
             to identify the optimal C and gamma for the RBF kernel.

    Phase 2: Sample size scaling study. Using the best hyperparameters from
             Phase 1, the SVM is retrained and evaluated at three sample
             sizes: 20k, 35k, and 50k. This directly addresses the unfair
             SVM comparison in T09 (where SVM used only 20k samples while
             RF and XGBoost used ~96k samples).

Memory note:
    SVM with RBF kernel has O(n^2) memory complexity for the kernel matrix.
    At 20k samples this is ~3.2 GB. At 50k it is ~20 GB. Sample sizes above
    50k are not tested in this script due to hardware constraints.

Usage:
    python src/models/t10_svm_combined.py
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
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.spatial_cv import drop_training_near_validation
from src.utils.estimators import Winsorizer
from src.utils.config import load_and_validate, get_path, get_feature_names

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/archive/config_baseline.yaml"
config = load_and_validate(CONFIG_PATH)
SEED = config["project"]["random_seed"]
FEATURES = get_feature_names(config)
TARGET = config["target"]["name"]
CLASS_NAMES = config["target"]["classes"]

CLASS_ID_MAP = {"water": 0, "vegetation": 1, "built_up": 2, "bare_land": 3}
CLASS_ID_TO_NAME = {v: k for k, v in CLASS_ID_MAP.items()}

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"

OUTPUT_DIR = get_path(config, "experiments") / "T10" / "svm_combined"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sample sizes to test in Phase 2
SAMPLE_SIZES = [20000, 35000, 50000]

print("=" * 70)
print("T10 - SVM Combined Phase 1+2")
print("=" * 70)
print(f"Features:     {len(FEATURES)}")
print(f"Classes:      {CLASS_NAMES}")
print(f"Seed:         {SEED}")
print(f"Sample sizes: {SAMPLE_SIZES}")
print(f"Output:       {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. Load Data
# ============================================================
print("\nLoading data...")
dtypes = {feat: "float32" for feat in FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + FEATURES

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Data loaded. Shape: {df.shape}")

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
points_joined = gpd.sjoin(gdf, blocks_subset, how="inner", predicate="within")
points_joined = points_joined.drop(columns=["index_right", "geometry"])

df_blocks = pd.DataFrame(points_joined)
df_blocks = df_blocks.rename(columns={"class_name": TARGET})
print(f"Points joined: {len(df_blocks)}")

# ============================================================
# 4. Development / Test Split
# ============================================================
with open(TEST_IDS_PATH, "r") as f:
    test_meta = json.load(f)

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)

print(f"Development: {len(dev_df)} samples, {dev_df['spatial_block_id'].nunique()} blocks")
print(f"Test:        {len(test_df)} samples, {test_df['spatial_block_id'].nunique()} blocks")

# ============================================================
# 5. Sampling helper
# ============================================================
# Per-class proportional caps. The total cap is enforced afterward.
PER_CLASS_RATIO = {
    "water": 0.05,
    "bare_land": 0.15,
    "vegetation": 0.30,
    "built_up": 0.50,
}


def subsample_training_fold(df_train, total_cap, seed=42):
    """
    Subsample the training fold to a total cap while preserving class
    proportionality and covering all classes.
    """
    rng = np.random.default_rng(seed)
    sampled_parts = []
    for cls in CLASS_NAMES:
        cls_df = df_train[df_train[TARGET] == cls]
        cls_cap = max(100, int(total_cap * PER_CLASS_RATIO[cls]))
        if len(cls_df) > cls_cap:
            idx = rng.choice(len(cls_df), size=cls_cap, replace=False)
            cls_df = cls_df.iloc[idx]
        sampled_parts.append(cls_df)

    df_sub = pd.concat(sampled_parts, ignore_index=True)

    if len(df_sub) > total_cap:
        idx = rng.choice(len(df_sub), size=total_cap, replace=False)
        df_sub = df_sub.iloc[idx].reset_index(drop=True)

    return df_sub


# ============================================================
# 6. Prepare data once
# ============================================================
X_dev = dev_df[FEATURES].values
y_dev = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

X_test = test_df[FEATURES].values
y_test = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

n_outer = 5
n_inner = 5
outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)

# ============================================================
# 7. PHASE 1: Hyperparameter Search at 20k Samples
# ============================================================
print("\n" + "=" * 70)
print("PHASE 1: Hyperparameter Search at 20,000 samples")
print("=" * 70)

param_grid = {
    "svm__C": [0.1, 1.0, 10.0, 100.0],
    "svm__gamma": ["scale", "auto"],
}
n_combos = 1
for v in param_grid.values():
    n_combos *= len(v)
print(f"Search space: {n_combos} combinations")
print(f"Total fits:   {n_combos * n_outer * n_inner}")

phase1_fold_results = []
t_phase1_start = time.time()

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

    train_sub = subsample_training_fold(train_df, total_cap=20000, seed=SEED + fold_idx)

    X_train = train_sub[FEATURES].values
    y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
    groups_train = train_sub["spatial_block_id"].values

    X_val = val_df[FEATURES].values
    y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

    inner_cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=SEED)

    pipeline = Pipeline([
        ("clip", Winsorizer()),
                ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=SEED,
            probability=False,
            cache_size=2000,
        )),
    ])

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )

    try:
        grid.fit(X_train, y_train, groups=groups_train)
    except TypeError:
        grid.fit(X_train, y_train)

    y_pred = grid.best_estimator_.predict(X_val)
    f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

    phase1_fold_results.append({
        "fold": fold_idx + 1,
        "f1_macro": float(f1),
        "best_params": grid.best_params_,
        "best_inner_score": float(grid.best_score_),
        "n_train_used": int(len(train_sub)),
        "n_val_used": int(len(val_df)),
        "time_sec": float(time.time() - t0),
    })

    print(f"  Fold {fold_idx + 1}: Macro F1 = {f1:.4f} "
          f"| Inner best = {grid.best_score_:.4f} "
          f"| Time = {time.time() - t0:.1f}s")
    print(f"    Best params: {grid.best_params_}")

phase1_f1_scores = [fr["f1_macro"] for fr in phase1_fold_results]
phase1_mean_f1 = float(np.mean(phase1_f1_scores))
phase1_std_f1 = float(np.std(phase1_f1_scores))

print(f"\nPhase 1 CV: {phase1_mean_f1:.4f} +/- {phase1_std_f1:.4f}")
print(f"Phase 1 time: {(time.time() - t_phase1_start) / 60:.1f} min")

# Best hyperparameters from Phase 1
best_fold = max(phase1_fold_results, key=lambda d: d["f1_macro"])
best_params = best_fold["best_params"]
best_C = best_params["svm__C"]
best_gamma = best_params["svm__gamma"]
print(f"\nBest hyperparameters: C={best_C}, gamma={best_gamma}")

phase1_summary = {
    "search_space_size": int(n_combos),
    "cv_mean_f1_macro": phase1_mean_f1,
    "cv_std_f1_macro": phase1_std_f1,
    "fold_details": phase1_fold_results,
    "best_params": best_params,
    "total_time_sec": float(time.time() - t_phase1_start),
}

with open(OUTPUT_DIR / "phase1_results.json", "w") as f:
    json.dump(phase1_summary, f, indent=4)

# ============================================================
# 8. PHASE 2: Sample Size Scaling
# ============================================================
print("\n" + "=" * 70)
print("PHASE 2: Sample Size Scaling with Best Hyperparameters")
print("=" * 70)

phase2_results = {}

for sample_size in SAMPLE_SIZES:
    print(f"\n--- Sample size: {sample_size:,} ---")
    t_size_start = time.time()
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

        train_sub = subsample_training_fold(
            train_df, total_cap=sample_size, seed=SEED + fold_idx
        )

        X_train = train_sub[FEATURES].values
        y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
        X_val = val_df[FEATURES].values
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

        pipeline = Pipeline([
            ("clip", Winsorizer()),
                ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel="rbf",
                C=best_C,
                gamma=best_gamma,
                class_weight="balanced",
                random_state=SEED,
                probability=False,
                cache_size=2000,
            )),
        ])

        try:
            pipeline.fit(X_train, y_train)
        except MemoryError:
            print(f"  Fold {fold_idx + 1}: MemoryError. Skipping.")
            continue

        y_pred = pipeline.predict(X_val)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        fold_results.append({
            "fold": fold_idx + 1,
            "f1_macro": float(f1),
            "n_train_used": int(len(train_sub)),
            "n_val_used": int(len(val_df)),
            "time_sec": float(time.time() - t0),
        })

        print(f"  Fold {fold_idx + 1}: Macro F1 = {f1:.4f} "
              f"| train = {len(train_sub)} | time = {time.time() - t0:.1f}s")

    if not fold_results:
        print(f"  No valid folds at size {sample_size}. Skipping.")
        phase2_results[sample_size] = {"skipped": True}
        continue

    f1_scores = [fr["f1_macro"] for fr in fold_results]
    mean_f1 = float(np.mean(f1_scores))
    std_f1 = float(np.std(f1_scores))

    print(f"  CV: {mean_f1:.4f} +/- {std_f1:.4f}")

    # Fit final model on full dev pool at this sample size
    print(f"  Fitting final model at {sample_size:,} samples...")
    dev_sub = subsample_training_fold(dev_df, total_cap=sample_size, seed=SEED)
    X_final = dev_sub[FEATURES].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    final_pipeline = Pipeline([
        ("clip", Winsorizer()),
                ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=best_C,
            gamma=best_gamma,
            class_weight="balanced",
            random_state=SEED,
            probability=False,
            cache_size=2000,
        )),
    ])
    final_pipeline.fit(X_final, y_final)

    y_test_pred = final_pipeline.predict(X_test)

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

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")

    phase2_results[sample_size] = {
        "cv_mean_f1_macro": mean_f1,
        "cv_std_f1_macro": std_f1,
        "fold_details": fold_results,
        "test_metrics": test_metrics,
        "classification_report": report,
        "total_time_sec": float(time.time() - t_size_start),
    }

    # Save model
    joblib.dump(final_pipeline, OUTPUT_DIR / f"SVM_{sample_size}.joblib")

    # Save incremental results
    with open(OUTPUT_DIR / "phase2_results.json", "w") as f:
        json.dump(phase2_results, f, indent=4)

# ============================================================
# 9. Summary
# ============================================================
print("\n" + "=" * 70)
print("SUMMARY: SVM Sample Size Study")
print("=" * 70)

# Load T09 baseline for comparison
t09_test_path = get_path(config, "experiments") / "T09" / "test_results.json"
if t09_test_path.exists():
    with open(t09_test_path, "r") as f:
        t09_test = {r["model"]: r for r in json.load(f)}
    t09_svm = t09_test.get("SVM", {})
    print(f"T09 SVM baseline (20k samples):")
    print(f"  CV Mean F1:  0.6259")
    print(f"  Test F1:     {t09_svm.get('test_f1_macro', 'N/A'):.4f}")
    print()

print(f"{'Sample Size':<15} {'CV Mean F1':<15} {'CV Std':<10} {'Test F1':<10} {'Test Acc':<10}")
print("-" * 65)

for sample_size in SAMPLE_SIZES:
    r = phase2_results.get(sample_size, {})
    if r.get("skipped"):
        print(f"{sample_size:<15} {'SKIPPED':<15}")
        continue
    print(f"{sample_size:<15} "
          f"{r['cv_mean_f1_macro']:<15.4f} "
          f"{r['cv_std_f1_macro']:<10.4f} "
          f"{r['test_metrics']['test_f1_macro']:<10.4f} "
          f"{r['test_metrics']['test_accuracy']:<10.4f}")

print("=" * 70)
print(f"\nAll results saved to: {OUTPUT_DIR.resolve()}")
print("Files:")
print(f"  - phase1_results.json (hyperparameter search)")
print(f"  - phase2_results.json (sample size scaling)")
for sample_size in SAMPLE_SIZES:
    model_file = OUTPUT_DIR / f"SVM_{sample_size}.joblib"
    if model_file.exists():
        print(f"  - SVM_{sample_size}.joblib")