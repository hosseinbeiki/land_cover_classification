"""
T09 - Baseline Model Training
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Implements Nested Spatial Cross-Validation (5x5) with StratifiedGroupKFold
for Random Forest, SVM, and XGBoost. Class weighting is applied per T03 v1.2.
Training-fold subsampling is applied to make the computation feasible
without violating the spatial CV protocol.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.estimators import LabelSafeXGBClassifier, Winsorizer
from src.utils.spatial_cv import (
    drop_training_near_validation,
    select_params_by_inner_score,
)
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

# Deterministic integer encoding for tree-based models (XGBoost)
CLASS_ID_MAP = {"water": 0, "vegetation": 1, "built_up": 2, "bare_land": 3}
CLASS_ID_TO_NAME = {v: k for k, v in CLASS_ID_MAP.items()}

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"
RESULTS_DIR = get_path(config, "experiments") / "T09"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Configuration loaded.")
print(f"Features: {len(FEATURES)}")
print(f"Classes: {CLASS_NAMES}")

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
# 3. Assign spatial_block_id via spatial join
# ============================================================
print("\nAssigning spatial block IDs...")
blocks = gpd.read_file(BLOCKS_PATH)
print(f"Blocks loaded. Shape: {blocks.shape}")
print(f"Block columns: {blocks.columns.tolist()}")

gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")

blocks_subset = blocks[["spatial_block_id", "is_test", "is_buffer", "is_development", "geometry"]].copy()
DEV_BLOCKS_GDF = blocks_subset[blocks_subset["is_development"]].copy()
CV_BUFFER_M = float(config["spatial_cv"].get("cv_buffer_m", 500))
points_joined = gpd.sjoin(gdf, blocks_subset, how="inner", predicate="within")
points_joined = points_joined.drop(columns=["index_right", "geometry"])

df_blocks = pd.DataFrame(points_joined)
df_blocks = df_blocks.rename(columns={"class_name": TARGET})

print(f"Points joined: {len(df_blocks)}")
print(f"Unique blocks: {df_blocks['spatial_block_id'].nunique()}")

# ============================================================
# 4. Split Development / Test
# ============================================================
print("\nSplitting Development / Test...")
with open(TEST_IDS_PATH, "r") as f:
    test_meta = json.load(f)

test_block_ids = test_meta["test_block_ids"]
print(f"Test blocks: {len(test_block_ids)}")

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)

print(f"Development Pool: {len(dev_df)} samples, {dev_df['spatial_block_id'].nunique()} blocks")
print(f"Independent Test: {len(test_df)} samples, {test_df['spatial_block_id'].nunique()} blocks")

print("\nDevelopment class distribution:")
print(dev_df[TARGET].value_counts())
print("\nTest class distribution:")
print(test_df[TARGET].value_counts())

# ============================================================
# 5. Training-fold subsampling helper
# ============================================================
SAMPLE_CAP = {
    "water": 5000,
    "bare_land": 15000,
    "vegetation": 30000,
    "built_up": 50000,
}

MODEL_TOTAL_CAP = {
    "RandomForest": 100000,
    "XGBoost": 100000,
    "SVM": 20000,
}


def subsample_training_fold(df_train, model_name, seed=42):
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

    total_cap = MODEL_TOTAL_CAP.get(model_name, len(df_sub))
    if len(df_sub) > total_cap:
        idx = rng.choice(len(df_sub), size=total_cap, replace=False)
        df_sub = df_sub.iloc[idx].reset_index(drop=True)

    return df_sub


# ============================================================
# 6. Model definitions and hyperparameter grids
# ============================================================
def make_models(seed):
    models = {
        "RandomForest": (
            RandomForestClassifier(
                random_state=seed,
                class_weight="balanced",
                n_jobs=-1,
            ),
            {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
            },
        ),
        "SVM": (
            Pipeline([
                ("clip", Winsorizer()),
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=seed,
                    probability=False,
                )),
            ]),
            {
                "svm__C": [1.0, 10.0],
                "svm__gamma": ["scale"],
            },
        ),
        "XGBoost": (
            LabelSafeXGBClassifier(
                random_state=seed,
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=-1,
            ),
            {
                "n_estimators": [100, 200],
                "max_depth": [4, 8],
                "learning_rate": [0.1],
            },
        ),
    }
    return models


# ============================================================
# 7. Nested Spatial CV
# ============================================================
print("\n" + "=" * 60)
print("Starting Nested Spatial Cross-Validation")
print("=" * 60)

X_dev = dev_df[FEATURES].values
y_dev = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

n_outer = 5
n_inner = 5
outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)

cv_results = []

for model_name, (estimator, param_grid) in make_models(SEED).items():
    print(f"\n--- Model: {model_name} ---")
    outer_f1_scores = []
    outer_fold_details = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        outer_cv.split(X_dev, y_dev, groups_dev)
    ):
        t0 = time.time()
        train_df = dev_df.iloc[train_idx].copy()
        val_df = dev_df.iloc[val_idx].copy()

        train_classes = set(train_df[TARGET].unique())
        val_classes = set(val_df[TARGET].unique())
        if train_classes != set(CLASS_NAMES) or val_classes != set(CLASS_NAMES):
            print(f"  Fold {fold_idx+1}: class coverage issue. Skipping.")
            continue

        # Leakage guard: drop training blocks that touch the validation blocks
        if CV_BUFFER_M > 0:
            n_before = len(train_df)
            train_df = drop_training_near_validation(
                train_df, val_df, DEV_BLOCKS_GDF, buffer_m=CV_BUFFER_M)
            print(f"  Fold {fold_idx+1}: {CV_BUFFER_M:.0f} m buffer removed "
                  f"{n_before - len(train_df)} of {n_before} training samples "
                  f"({(n_before - len(train_df)) / n_before:.0%})")

        train_sub = subsample_training_fold(train_df, model_name, seed=SEED + fold_idx)

        X_train = train_sub[FEATURES].values
        y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
        groups_train = train_sub["spatial_block_id"].values

        X_val = val_df[FEATURES].values
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

        inner_cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=SEED)

        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=0,
            refit=True,
        )

        # Inner CV must be grouped by spatial block; no silent fallback.
        grid.fit(X_train, y_train, groups=groups_train)

        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_val)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        outer_f1_scores.append(f1)
        outer_fold_details.append({
            "fold": fold_idx + 1,
            "f1_macro": float(f1),
            "best_params": grid.best_params_,
            "inner_best_score": float(grid.best_score_),
            "n_train_used": int(len(train_sub)),
            "n_val_used": int(len(val_df)),
            "time_sec": float(time.time() - t0),
        })

        print(f"  Fold {fold_idx+1}: Macro F1 = {f1:.4f} "
              f"(train={len(train_sub)}, val={len(val_df)}, "
              f"time={time.time()-t0:.1f}s)")

    mean_f1 = float(np.mean(outer_f1_scores)) if outer_f1_scores else float("nan")
    std_f1 = float(np.std(outer_f1_scores)) if outer_f1_scores else float("nan")
    print(f"  {model_name}: Mean Macro F1 = {mean_f1:.4f} +/- {std_f1:.4f}")

    cv_results.append({
        "model": model_name,
        "mean_f1_macro": mean_f1,
        "std_f1_macro": std_f1,
        "n_folds": len(outer_f1_scores),
        "fold_details": outer_fold_details,
    })

with open(RESULTS_DIR / "cv_results.json", "w") as f:
    json.dump(cv_results, f, indent=4)
print(f"\nCV results saved to {RESULTS_DIR / 'cv_results.json'}")

# ============================================================
# 8. Train final models on full Development Pool
# ============================================================
print("\n" + "=" * 60)
print("Training final models on full Development Pool")
print("=" * 60)

final_models = {}

for model_name, (estimator, param_grid) in make_models(SEED).items():
    all_params = [
        d["best_params"] for cr in cv_results
        if cr["model"] == model_name
        for d in cr["fold_details"]
    ]
    if not all_params:
        print(f"  {model_name}: no valid CV folds, skipping final fit.")
        continue

    # Select by INNER-CV score only (never by outer-fold validation F1)
    fold_details_for_model = [
        d for cr in cv_results if cr["model"] == model_name
        for d in cr["fold_details"]
    ]
    best_params = select_params_by_inner_score(fold_details_for_model)
    print(f"  {model_name}: using params selected by inner CV: {best_params}")

    dev_sub = subsample_training_fold(dev_df, model_name, seed=SEED)
    X_final = dev_sub[FEATURES].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    estimator.set_params(**best_params)
    estimator.fit(X_final, y_final)
    final_models[model_name] = estimator
    joblib.dump(estimator, RESULTS_DIR / f"{model_name}_model.joblib")

    print(f"  {model_name}: final model fitted on {len(dev_sub)} samples")

# ============================================================
# 9. Final evaluation on Independent Test
# ============================================================
print("\n" + "=" * 60)
print("Final evaluation on Independent Test")
print("=" * 60)

X_test = test_df[FEATURES].values
y_test = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

target_names = [CLASS_ID_TO_NAME[i] for i in sorted(CLASS_ID_TO_NAME.keys())]
label_ids = list(CLASS_ID_MAP.values())

final_results = []
for model_name, model in final_models.items():
    print(f"\n--- {model_name} ---")
    y_pred = model.predict(X_test)

    metrics = {
        "model": model_name,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "test_precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "test_f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
    }

    print(f"  Accuracy:          {metrics['test_accuracy']:.4f}")
    print(f"  Macro F1:          {metrics['test_f1_macro']:.4f}")
    print(f"  Macro Precision:   {metrics['test_precision_macro']:.4f}")
    print(f"  Macro Recall:      {metrics['test_recall_macro']:.4f}")

    report = classification_report(
        y_test, y_pred,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=label_ids)
    metrics["classification_report"] = report
    metrics["confusion_matrix"] = cm.tolist()

    print(f"\n  Classification report ({model_name}):")
    print(classification_report(
        y_test, y_pred,
        labels=label_ids,
        target_names=target_names,
        zero_division=0,
    ))

    final_results.append(metrics)

with open(RESULTS_DIR / "test_results.json", "w") as f:
    json.dump(final_results, f, indent=4)
print(f"\nFinal results saved to {RESULTS_DIR / 'test_results.json'}")

# ============================================================
# 10. Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"{'Model':<15} {'CV Mean F1':<12} {'Test Macro F1':<15} {'Test Acc':<10}")
print("-" * 60)
for cr in cv_results:
    model_name = cr["model"]
    fr = next((r for r in final_results if r["model"] == model_name), None)
    if fr:
        print(f"{model_name:<15} {cr['mean_f1_macro']:<12.4f} "
              f"{fr['test_f1_macro']:<15.4f} {fr['test_accuracy']:<10.4f}")
print("=" * 60)

print(f"\nAll outputs saved to: {RESULTS_DIR.resolve()}")
