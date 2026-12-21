"""
T10 - Phase 7: Seed Sensitivity Analysis
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Verifies that the final model (F28_Tex21, XGBoost) is stable across
different random seeds, as required by Q1 standards.

Each seed independently determines:
    - The training-fold subsample (same class ratios, different random draw)
    - The StratifiedGroupKFold shuffle
    - The XGBoost internal randomness (tree construction, subsampling)

Results are compared across seeds to verify that the reported performance
is not an artifact of a particular random initialization.

Usage:
    python src/models/t10_phase7_seed_sensitivity.py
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

# Final feature stack: F28_Tex21 (from Phase 6B)
REMOVED = {"MNDWI", "AWEI", "IBI"}
FEATURES = [f for f in ALL_FEATURES if f not in REMOVED] + ["Slope", "Topo_Tex_21"]

# Seeds to test (BASE_SEED included first)
SEEDS = [BASE_SEED, 123, 2024]

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
ST_CSV = get_path(config, "data_processed") / "slope_texture_features.csv"
MT_CSV = get_path(config, "data_processed") / "multi_scale_texture.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"

OUTPUT_DIR = get_path(config, "experiments") / "T10" / "phase7_seed_sensitivity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ensure_fresh_results(OUTPUT_DIR, [DATA_PATH, ST_CSV, MT_CSV],
                     extra=f"buffer={config['spatial_cv'].get('cv_buffer_m', 500)}")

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

print("=" * 70)
print("T10 - Phase 7: Seed Sensitivity Analysis")
print("=" * 70)
print(f"Features: {len(FEATURES)} (F28_Tex21)")
print(f"Seeds:    {SEEDS}")
print(f"Output:   {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. Load Data (once, reused for all seeds)
# ============================================================
print("\nLoading data...")

dtypes = {feat: "float32" for feat in ALL_FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + ALL_FEATURES

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Base data: {df.shape}")

# Attach Slope (Phase 5) and Topo_Tex_21 (Phase 6)
st_df = pd.read_csv(ST_CSV)
mt_df = pd.read_csv(MT_CSV)
assert len(st_df) == len(df), "Row mismatch for slope"
assert len(mt_df) == len(df), "Row mismatch for texture"

df["Slope"] = st_df["Slope"].values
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
# 4. Dev/Test Split (fixed, independent of seed)
# ============================================================
with open(TEST_IDS_PATH, "r") as f:
    _ = json.load(f)

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)
print(f"Development: {len(dev_df):,}")
print(f"Test:        {len(test_df):,}")

# ============================================================
# 5. Sampling Helper (seed-controlled)
# ============================================================
def subsample_training_fold(df_train, seed):
    """Apply T09 sampling caps using the given seed."""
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
# 6. Seed Loop
# ============================================================
n_outer = 5
y_test_all = test_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
X_test = test_df[FEATURES].values

results_path = OUTPUT_DIR / "phase7_results.json"
if results_path.exists():
    with open(results_path, "r") as f:
        all_results = json.load(f)
    print(f"\nLoaded existing results for seeds: {list(all_results.keys())}")
else:
    all_results = {}

for seed in SEEDS:
    seed_key = f"seed_{seed}"
    if seed_key in all_results and all_results[seed_key].get("completed"):
        print(f"\n{seed_key}: already completed, skipping.")
        continue

    print("\n" + "=" * 70)
    print(f"SEED = {seed}")
    print("=" * 70)

    t_start = time.time()

    X_dev = dev_df[FEATURES].values
    y_dev = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
    groups_dev = dev_df["spatial_block_id"].values

    # Outer CV with this seed
    outer_cv = StratifiedGroupKFold(
        n_splits=n_outer, shuffle=True, random_state=seed
    )
    fold_splits = list(outer_cv.split(X_dev, y_dev, groups_dev))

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
            print(f"  Fold {fold_idx + 1}: class coverage issue, skipping.")
            continue

        # Sampling uses seed + fold index for reproducibility
        train_sub = subsample_training_fold(train_df, seed=seed + fold_idx)

        X_train = train_sub[FEATURES].values
        y_train = train_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)
        X_val = val_df[FEATURES].values
        y_val = val_df[TARGET].map(CLASS_ID_MAP).values.astype(int)

        params = dict(XGB_BASE_PARAMS)
        params["random_state"] = seed

        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        fold_results.append({
            "fold": fold_idx + 1,
            "f1_macro": float(f1),
            "time_sec": float(time.time() - t0),
        })
        print(f"  Fold {fold_idx + 1}: F1 = {f1:.4f}")

    cv_scores = [fr["f1_macro"] for fr in fold_results]
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))
    print(f"  CV Macro F1: {cv_mean:.4f} +/- {cv_std:.4f}")

    # Final fit with same seed
    dev_sub = subsample_training_fold(dev_df, seed=seed)
    X_final = dev_sub[FEATURES].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    final_params = dict(XGB_BASE_PARAMS)
    final_params["random_state"] = seed

    final_model = XGBClassifier(**final_params)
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

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"  Bare_land F1:  {per_class_f1['bare_land']:.4f}")

    all_results[seed_key] = {
        "seed": seed,
        "cv_mean_f1_macro": cv_mean,
        "cv_std_f1_macro": cv_std,
        "fold_details": fold_results,
        "test_metrics": test_metrics,
        "per_class_f1": per_class_f1,
        "total_time_sec": float(time.time() - t_start),
        "completed": True,
    }

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=4)

    joblib.dump(final_model, OUTPUT_DIR / f"XGBoost_seed_{seed}.joblib")
    print(f"  Saved: seed_{seed}")

# ============================================================
# 7. Summary
# ============================================================
print("\n" + "=" * 70)
print("SEED SENSITIVITY SUMMARY")
print("=" * 70)

print(f"{'Seed':<8} {'CV F1':<12} {'CV Std':<10} {'Test F1':<12} "
      f"{'Test Acc':<12} {'Bare_F1':<10}")
print("-" * 75)

cv_means = []
cv_stds = []
test_f1s = []
test_accs = []
bare_f1s = []

for seed in SEEDS:
    seed_key = f"seed_{seed}"
    if seed_key not in all_results:
        continue
    r = all_results[seed_key]
    print(f"{seed:<8} "
          f"{r['cv_mean_f1_macro']:<12.4f} "
          f"{r['cv_std_f1_macro']:<10.4f} "
          f"{r['test_metrics']['test_f1_macro']:<12.4f} "
          f"{r['test_metrics']['test_accuracy']:<12.4f} "
          f"{r['per_class_f1']['bare_land']:<10.4f}")
    cv_means.append(r["cv_mean_f1_macro"])
    cv_stds.append(r["cv_std_f1_macro"])
    test_f1s.append(r["test_metrics"]["test_f1_macro"])
    test_accs.append(r["test_metrics"]["test_accuracy"])
    bare_f1s.append(r["per_class_f1"]["bare_land"])

print("-" * 75)

cv_mean_across_seeds = float(np.mean(cv_means))
cv_std_across_seeds = float(np.std(cv_means))
test_f1_mean = float(np.mean(test_f1s))
test_f1_std = float(np.std(test_f1s))
test_acc_mean = float(np.mean(test_accs))
test_acc_std = float(np.std(test_accs))
bare_f1_mean = float(np.mean(bare_f1s))
bare_f1_std = float(np.std(bare_f1s))

print(f"\nACROSS SEEDS (n={len(SEEDS)}):")
print(f"  CV F1:    {cv_mean_across_seeds:.4f} +/- {cv_std_across_seeds:.4f}")
print(f"  Test F1:  {test_f1_mean:.4f} +/- {test_f1_std:.4f}")
print(f"  Test Acc: {test_acc_mean:.4f} +/- {test_acc_std:.4f}")
print(f"  Bare F1:  {bare_f1_mean:.4f} +/- {bare_f1_std:.4f}")

# Coefficient of variation
cv_percent = 100 * test_f1_std / test_f1_mean
print(f"\n  Test F1 CV (percent): {cv_percent:.2f}%")

# Statistical test across seeds (one-way ANOVA on CV fold scores)
if len(cv_means) >= 3:
    # Collect all fold scores across seeds for ANOVA
    all_fold_scores = []
    for seed in SEEDS:
        seed_key = f"seed_{seed}"
        if seed_key in all_results:
            scores = [fr["f1_macro"] for fr in all_results[seed_key]["fold_details"]]
            all_fold_scores.append(scores)

    if len(all_fold_scores) >= 3:
        try:
            f_stat, p_value = scipy_stats.f_oneway(*all_fold_scores)
            print(f"\n  ANOVA across seeds (CV fold scores):")
            print(f"    F-statistic: {f_stat:.4f}")
            print(f"    p-value:     {p_value:.4f}")
        except Exception as e:
            print(f"  ANOVA failed: {e}")
            p_value = None
    else:
        p_value = None
else:
    p_value = None

# ============================================================
# 8. Decision Rule
# ============================================================
print("\n" + "=" * 70)
print("DECISION RULE (Q1 Seed Stability Criteria)")
print("=" * 70)

if test_f1_std < 0.01:
    verdict = "STABLE"
    decision = (
        "Test F1 std < 0.01 across seeds. The model is stable and "
        "the reported performance is not an artifact of the seed."
    )
elif test_f1_std < 0.02:
    verdict = "ACCEPTABLE"
    decision = (
        "Test F1 std between 0.01 and 0.02. Results are acceptable but "
        "the variability should be reported alongside the mean."
    )
else:
    verdict = "UNSTABLE"
    decision = (
        "Test F1 std > 0.02. Investigate sources of variability "
        "(sampling, class imbalance, model randomness) before publication."
    )

print(f"Test F1 std = {test_f1_std:.4f}")
print(f"VERDICT: {verdict}")
print(f"DECISION: {decision}")

if p_value is not None:
    print(f"\nStatistical note:")
    if p_value > 0.05:
        print(f"  ANOVA p-value = {p_value:.4f} (> 0.05): "
              f"No significant difference between seeds.")
    else:
        print(f"  ANOVA p-value = {p_value:.4f} (< 0.05): "
              f"Seeds produce statistically different CV scores. Review.")

# ============================================================
# 9. Save Summary
# ============================================================
summary = {
    "seeds": SEEDS,
    "cv_f1_mean": cv_mean_across_seeds,
    "cv_f1_std": cv_std_across_seeds,
    "test_f1_mean": test_f1_mean,
    "test_f1_std": test_f1_std,
    "test_accuracy_mean": test_acc_mean,
    "test_accuracy_std": test_acc_std,
    "bare_land_f1_mean": bare_f1_mean,
    "bare_land_f1_std": bare_f1_std,
    "coefficient_of_variation_percent": float(cv_percent),
    "verdict": verdict,
    "anova_p_value": float(p_value) if p_value is not None else None,
    "results_by_seed": {
        f"seed_{s}": {
            "cv_f1": all_results[f"seed_{s}"]["cv_mean_f1_macro"],
            "test_f1": all_results[f"seed_{s}"]["test_metrics"]["test_f1_macro"],
            "test_acc": all_results[f"seed_{s}"]["test_metrics"]["test_accuracy"],
            "bare_f1": all_results[f"seed_{s}"]["per_class_f1"]["bare_land"],
        }
        for s in SEEDS if f"seed_{s}" in all_results
    },
}

with open(OUTPUT_DIR / "phase7_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print(f"\nAll results: {results_path.resolve()}")
print(f"Summary:     {(OUTPUT_DIR / 'phase7_summary.json').resolve()}")
