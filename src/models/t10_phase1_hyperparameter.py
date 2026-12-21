"""
T10 - Phase 1: Enhanced Hyperparameter Search
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Expanded hyperparameter search for RandomForest, SVM, XGBoost under the
same Nested Spatial Cross-Validation protocol as T09.

Design notes:
    - n_jobs=1 for all estimators to avoid CPU contention with the
      GridSearchCV parallel loop.
    - XGBoost uses a 24-combination grid over max_depth and learning_rate,
      with n_estimators fixed at 500 during the inner CV search.
    - After CV, the final XGBoost model is refit with n_estimators=2000
      and early_stopping_rounds=30 on a stratified 15% holdout from the
      Development Pool. This is a standard Q1 practice that avoids
      data leakage while enabling early stopping.

Usage:
    python src/models/t10_phase1_hyperparameter.py --model rf
    python src/models/t10_phase1_hyperparameter.py --model xgb
    python src/models/t10_phase1_hyperparameter.py --model svm
"""

import os
import sys
import json
import time
import argparse
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV, StratifiedGroupKFold, train_test_split
)
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score
)
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.spatial_cv import drop_training_near_validation, select_params_by_inner_score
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

PHASE1_DIR = get_path(config, "experiments") / "T10" / "phase1_hyperparameter_search"
PHASE1_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("T10 - Phase 1: Enhanced Hyperparameter Search")
print("=" * 70)
print(f"Features: {len(FEATURES)}")
print(f"Classes:  {CLASS_NAMES}")
print(f"Seed:     {SEED}")
print(f"Output:   {PHASE1_DIR.resolve()}")

# ============================================================
# 2. Command Line Argument
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["rf", "svm", "xgb", "all"],
    default="all",
)
args = parser.parse_args()

MODEL_MAP = {"rf": "RandomForest", "svm": "SVM", "xgb": "XGBoost"}
if args.model == "all":
    models_to_run = ["XGBoost", "SVM", "RandomForest"]
else:
    models_to_run = [MODEL_MAP[args.model]]

print(f"Models to run: {models_to_run}")

# ============================================================
# 3. Load Data
# ============================================================
print("\nLoading data...")
dtypes = {feat: "float32" for feat in FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + FEATURES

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
# 6. Sampling Caps (identical to T09 for fair comparison)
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
# 7. XGBoost Early Stopping Wrapper
# ============================================================
class XGBWithEarlyStopping(BaseEstimator, ClassifierMixin):
    """
    XGBoost classifier with internal early stopping.

    Uses a deterministic stratified 15% holdout from the training data
    for early stopping validation. This holdout is created inside each
    fit call, so it never touches the outer validation fold.
    """

    def __init__(
        self,
        n_estimators=2000,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y, **fit_params):
        X_tr, X_es, y_tr, y_es = train_test_split(
            X, y,
            test_size=0.15,
            random_state=self.random_state,
            stratify=y,
        )

        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            early_stopping_rounds=self.early_stopping_rounds,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            eval_metric="mlogloss",
            tree_method="hist",
        )
        self.model_.fit(
            X_tr, y_tr,
            eval_set=[(X_es, y_es)],
            verbose=False,
        )
        self.best_iteration_ = getattr(self.model_, "best_iteration", None)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


# ============================================================
# 8. Model and Search Space Definitions
# ============================================================
def make_models(seed):
    """
    Search space designed for quality and tractability.

    XGBoost uses a 24-combination grid over max_depth and learning_rate
    with n_estimators=500 fixed during the CV search. The final model
    is refit with the XGBWithEarlyStopping wrapper.
    """
    models = {
        "RandomForest": (
            RandomForestClassifier(
                random_state=seed,
                class_weight="balanced",
                n_jobs=1,
            ),
            {
                "n_estimators": [200, 500],
                "max_depth": [20, 30, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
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
                "svm__C": [0.1, 1.0, 10.0, 100.0],
                "svm__gamma": ["scale", "auto"],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=500,
                random_state=seed,
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=1,
            ),
            {
                "max_depth": [4, 6, 8, 10],
                "learning_rate": [0.05, 0.1, 0.2],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        ),
    }
    return models


def count_combinations(param_grid):
    n = 1
    for v in param_grid.values():
        n *= len(v)
    return n


# ============================================================
# 9. Main Loop
# ============================================================
X_dev = dev_df[FEATURES].values
y_dev = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

X_test = test_df[FEATURES].values
y_test = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

n_outer = 5
n_inner = 5
outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)

results_path = PHASE1_DIR / "phase1_results.json"
if results_path.exists():
    with open(results_path, "r") as f:
        all_results = json.load(f)
    print(f"\nLoaded existing results: {list(all_results.keys())}")
else:
    all_results = {}

for model_name in models_to_run:
    print("\n" + "=" * 70)
    print(f"Model: {model_name}")
    print("=" * 70)

    estimator, param_grid = make_models(SEED)[model_name]
    n_combos = count_combinations(param_grid)
    print(f"Search space: {n_combos} combinations")
    print(f"Total fits: {n_combos * n_outer * n_inner}")

    t_start = time.time()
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

        train_sub = subsample_training_fold(train_df, model_name, seed=SEED + fold_idx)

        X_train = train_sub[FEATURES].values
        y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
        groups_train = train_sub["spatial_block_id"].values

        X_val = val_df[FEATURES].values
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

        inner_cv = StratifiedGroupKFold(
            n_splits=n_inner, shuffle=True, random_state=SEED
        )

        grid = GridSearchCV(
            estimator=estimator,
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

        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_val)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        fold_results.append({
            "fold": fold_idx + 1,
            "f1_macro": float(f1),
            "best_params": grid.best_params_,
            "best_inner_score": float(grid.best_score_),
            "inner_best_score": float(grid.best_score_),
            "n_train_used": int(len(train_sub)),
            "n_val_used": int(len(val_df)),
            "time_sec": float(time.time() - t0),
        })

        print(f"  Fold {fold_idx + 1}: Macro F1 = {f1:.4f} "
              f"| Inner best = {grid.best_score_:.4f} "
              f"| Time = {time.time() - t0:.1f}s")
        print(f"    Best params: {grid.best_params_}")

    f1_scores = [fr["f1_macro"] for fr in fold_results]
    mean_f1 = float(np.mean(f1_scores)) if f1_scores else float("nan")
    std_f1 = float(np.std(f1_scores)) if f1_scores else float("nan")

    print(f"\n  {model_name} CV: {mean_f1:.4f} +/- {std_f1:.4f}")

    # --------------------------------------------------------
    # Final model fit
    # --------------------------------------------------------
    if fold_results:
        # Select by INNER-CV score only; the outer-fold F1 must not drive selection
        best_params = select_params_by_inner_score(fold_results)
        print(f"  Final params (inner-CV selection): {best_params}")

        dev_sub = subsample_training_fold(dev_df, model_name, seed=SEED)
        X_final = dev_sub[FEATURES].values
        y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

        final_fit_info = {}

        if model_name == "XGBoost":
            # Refit with early stopping for the final model
            print("  Refitting final XGBoost with early stopping...")
            final_estimator = XGBWithEarlyStopping(
                n_estimators=2000,
                max_depth=best_params["max_depth"],
                learning_rate=best_params["learning_rate"],
                subsample=best_params["subsample"],
                colsample_bytree=best_params["colsample_bytree"],
                early_stopping_rounds=30,
                random_state=SEED,
                n_jobs=1,
            )
            t_es = time.time()
            final_estimator.fit(X_final, y_final)
            final_fit_info = {
                "used_early_stopping": True,
                "best_iteration": int(final_estimator.best_iteration_)
                    if final_estimator.best_iteration_ is not None else None,
                "time_sec": float(time.time() - t_es),
            }
            print(f"    Best iteration: {final_fit_info['best_iteration']}")
        else:
            # Standard fit for RF and SVM
            estimator.set_params(**best_params)
            final_estimator = estimator
            final_estimator.fit(X_final, y_final)
            final_fit_info = {"used_early_stopping": False}

        model_path = PHASE1_DIR / f"{model_name}_model.joblib"
        joblib.dump(final_estimator, model_path)
        print(f"  Model saved: {model_path.name}")

        # Test evaluation
        y_test_pred = final_estimator.predict(X_test)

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

        print(f"  Test Macro F1:  {test_metrics['test_f1_macro']:.4f}")
        print(f"  Test Accuracy:  {test_metrics['test_accuracy']:.4f}")

        all_results[model_name] = {
            "search_space_size": int(n_combos),
            "total_fits": int(n_combos * n_outer * n_inner),
            "total_time_sec": float(time.time() - t_start),
            "cv_mean_f1_macro": mean_f1,
            "cv_std_f1_macro": std_f1,
            "fold_details": fold_results,
            "final_params": best_params,
            "final_fit_info": final_fit_info,
            "test_metrics": test_metrics,
        }

        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=4)
        print(f"  Results saved: {results_path.name}")

print("\n" + "=" * 70)
print("Phase 1 Completed")
print("=" * 70)

# ============================================================
# 10. Summary Table
# ============================================================
print("\n" + "=" * 70)
print("SUMMARY: T09 vs T10 Phase 1")
print("=" * 70)

t09_cv_path = get_path(config, "experiments") / "T09" / "cv_results.json"
t09_test_path = get_path(config, "experiments") / "T09" / "test_results.json"

if t09_cv_path.exists() and t09_test_path.exists():
    with open(t09_cv_path, "r") as f:
        t09_cv = {r["model"]: r for r in json.load(f)}
    with open(t09_test_path, "r") as f:
        t09_test = {r["model"]: r for r in json.load(f)}

    print(f"{'Model':<15} {'T09 CV':<10} {'T10 CV':<10} {'Delta':<10} "
          f"{'T09 Test':<10} {'T10 Test':<10} {'Delta':<10}")
    print("-" * 90)

    for model_name in ["RandomForest", "SVM", "XGBoost"]:
        if model_name not in all_results:
            continue
        t09_c = t09_cv.get(model_name, {})
        t09_t = t09_test.get(model_name, {})
        t10_r = all_results[model_name]

        dcv = t10_r["cv_mean_f1_macro"] - t09_c.get("mean_f1_macro", 0)
        dtest = t10_r["test_metrics"]["test_f1_macro"] - t09_t.get("test_f1_macro", 0)

        print(f"{model_name:<15} "
              f"{t09_c.get('mean_f1_macro', 0):<10.4f} "
              f"{t10_r['cv_mean_f1_macro']:<10.4f} "
              f"{dcv:+.4f}   "
              f"{t09_t.get('test_f1_macro', 0):<10.4f} "
              f"{t10_r['test_metrics']['test_f1_macro']:<10.4f} "
              f"{dtest:+.4f}")