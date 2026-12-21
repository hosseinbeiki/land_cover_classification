"""
T09 - Feature Importance and Confusion Matrix Analysis
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

This script produces:
    1. Feature importance for RandomForest, XGBoost (native impurity/gain)
       and SVM (permutation importance on a sample of the test set).
    2. Confusion matrix plots for all three models (from saved JSON).
    3. Comparative bar charts of CV vs Test Macro F1.
    4. Per-class F1 comparison across models.

All outputs are saved to results/figures/T09_*.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from pathlib import Path
from sklearn.inspection import permutation_importance

sys.path.append(str(Path(__file__).resolve().parents[2]))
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

T09_DIR = get_path(config, "experiments") / "T09"
FIGURES_DIR = get_path(config, "figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CV_RESULTS_PATH = T09_DIR / "cv_results.json"
TEST_RESULTS_PATH = T09_DIR / "test_results.json"

if not CV_RESULTS_PATH.exists() or not TEST_RESULTS_PATH.exists():
    print("ERROR: T09 results not found. Run train_baseline.py first.")
    sys.exit(1)

print("Configuration loaded.")
print(f"Features: {len(FEATURES)}")
print(f"Figures output: {FIGURES_DIR.resolve()}")

# ============================================================
# 2. Load saved results
# ============================================================
with open(CV_RESULTS_PATH, "r") as f:
    cv_results = json.load(f)

with open(TEST_RESULTS_PATH, "r") as f:
    test_results = json.load(f)

print("\nLoaded CV and Test results.")


# ============================================================
# 3. Feature Importance
# ============================================================
print("\n" + "=" * 60)
print("Feature Importance Analysis")
print("=" * 60)

importance_records = []

# --- Native importance for tree-based models ---
for model_name in ["RandomForest", "XGBoost"]:
    model_path = T09_DIR / f"{model_name}_model.joblib"
    if not model_path.exists():
        print(f"  {model_name} model not found, skipping.")
        continue

    model = joblib.load(model_path)
    if not hasattr(model, "feature_importances_"):
        print(f"  {model_name} has no feature_importances_, skipping.")
        continue

    importances = model.feature_importances_
    for feat, imp in zip(FEATURES, importances):
        importance_records.append({
            "model": model_name,
            "method": "native",
            "feature": feat,
            "importance": float(imp),
        })

    # Also compute normalized importance for readability
    total = importances.sum()
    print(f"\n--- {model_name} (native importance, top 10) ---")
    sorted_idx = np.argsort(importances)[::-1]
    for rank, idx in enumerate(sorted_idx[:10], start=1):
        print(f"  {rank:>2}. {FEATURES[idx]:<25} {importances[idx]:.4f} "
              f"({100 * importances[idx] / total:.2f}%)")


# --- Permutation importance for SVM on a sample of the test set ---
print("\n--- SVM (permutation importance on sample) ---")

# Load a sample of the test set for SVM permutation importance
SAMPLE_SIZE = 20000

print("Loading test data sample...")
dtypes = {feat: "float32" for feat in FEATURES}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + FEATURES
df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)

blocks = gpd.read_file(BLOCKS_PATH)
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")

blocks_subset = blocks[["spatial_block_id", "is_test", "geometry"]].copy()
points_joined = gpd.sjoin(gdf, blocks_subset, how="inner", predicate="within")
points_joined = points_joined.drop(columns=["index_right", "geometry"])

df_blocks = pd.DataFrame(points_joined)
test_df = df_blocks[df_blocks["is_test"] == True].copy()

# Deterministic stratified subsample
rng = np.random.default_rng(SEED)
sampled_parts = []
for cls in CLASS_NAMES:
    cls_df = test_df[test_df["class_name"] == cls]
    n_take = min(len(cls_df), max(100, SAMPLE_SIZE // 4))
    if len(cls_df) > n_take:
        idx = rng.choice(len(cls_df), size=n_take, replace=False)
        cls_df = cls_df.iloc[idx]
    sampled_parts.append(cls_df)
test_sample = pd.concat(sampled_parts, ignore_index=True)

X_sample = test_sample[FEATURES].values
y_sample = test_sample["class_name"].map(CLASS_ID_MAP).values.astype(int)

print(f"  Sample size for permutation: {len(test_sample)}")

svm_path = T09_DIR / "SVM_final.joblib"
if svm_path.exists():
    svm_model = joblib.load(svm_path)
    perm_result = permutation_importance(
        svm_model, X_sample, y_sample,
        n_repeats=5,
        random_state=SEED,
        scoring="f1_macro",
        n_jobs=-1,
    )
    for feat, imp in zip(FEATURES, perm_result.importances_mean):
        importance_records.append({
            "model": "SVM",
            "method": "permutation",
            "feature": feat,
            "importance": float(imp),
        })

    sorted_idx = np.argsort(perm_result.importances_mean)[::-1]
    print(f"\n  Top 10 features by permutation importance:")
    for rank, idx in enumerate(sorted_idx[:10], start=1):
        print(f"  {rank:>2}. {FEATURES[idx]:<25} {perm_result.importances_mean[idx]:.5f}")

# Save feature importance
importance_df = pd.DataFrame(importance_records)
importance_path = T09_DIR / "feature_importance.csv"
importance_df.to_csv(importance_path, index=False)
print(f"\nFeature importance saved: {importance_path.resolve()}")


# ============================================================
# 4. Feature Importance Plot
# ============================================================
print("\nGenerating feature importance plots...")

model_names_plot = ["RandomForest", "XGBoost", "SVM"]
fig, axes = plt.subplots(1, 3, figsize=(20, 8))

for ax, model_name in zip(axes, model_names_plot):
    sub = importance_df[importance_df["model"] == model_name].copy()
    if sub.empty:
        ax.set_title(f"{model_name} - no data")
        continue

    sub = sub.sort_values("importance", ascending=True).tail(20)
    ax.barh(sub["feature"], sub["importance"], color="steelblue")
    ax.set_title(f"{model_name} (Top 20)")
    ax.set_xlabel("Importance")
    ax.grid(True, alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "T09_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {FIGURES_DIR / 'T09_feature_importance.png'}")


# ============================================================
# 5. Confusion Matrix Plots (from saved JSON)
# ============================================================
print("\nGenerating confusion matrix plots...")

# Sort target names in the same order as CLASS_ID_MAP
target_names = [CLASS_ID_TO_NAME[i] for i in sorted(CLASS_ID_TO_NAME.keys())]

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, result in zip(axes, test_results):
    model_name = result["model"]
    cm = np.array(result["confusion_matrix"])

    # Normalize by row (true labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    sns.heatmap(
        cm_norm,
        annot=True, fmt=".2f",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
        cbar=False,
        vmin=0, vmax=1,
    )
    ax.set_title(f"{model_name}\nMacro F1 = {result['test_f1_macro']:.4f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "T09_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {FIGURES_DIR / 'T09_confusion_matrices.png'}")


# ============================================================
# 6. CV vs Test Macro F1 Comparison
# ============================================================
print("\nGenerating CV vs Test comparison plot...")

model_order = ["RandomForest", "SVM", "XGBoost"]
cv_means = []
cv_stds = []
test_means = []

for model_name in model_order:
    cr = next((c for c in cv_results if c["model"] == model_name), None)
    tr = next((r for r in test_results if r["model"] == model_name), None)
    cv_means.append(cr["mean_f1_macro"] if cr else np.nan)
    cv_stds.append(cr["std_f1_macro"] if cr else 0.0)
    test_means.append(tr["test_f1_macro"] if tr else np.nan)

x = np.arange(len(model_order))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width / 2, cv_means, width, yerr=cv_stds,
               capsize=5, label="CV Mean Macro F1 (5-fold)", color="steelblue")
bars2 = ax.bar(x + width / 2, test_means, width,
               label="Test Macro F1 (Independent)", color="indianred")

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(model_order)
ax.set_ylabel("Macro F1")
ax.set_title("CV vs Independent Test Macro F1")
ax.set_ylim(0, 1.0)
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "T09_cv_vs_test_f1.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {FIGURES_DIR / 'T09_cv_vs_test_f1.png'}")


# ============================================================
# 7. Per-Class F1 Comparison
# ============================================================
print("\nGenerating per-class F1 comparison plot...")

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(target_names))
width = 0.25
colors = ["steelblue", "indianred", "seagreen"]

for i, result in enumerate(test_results):
    model_name = result["model"]
    report = result["classification_report"]
    f1_scores = [report[cls]["f1-score"] for cls in target_names]
    bars = ax.bar(x + (i - 1) * width, f1_scores, width,
                  label=model_name, color=colors[i])
    for bar, f1 in zip(bars, f1_scores):
        ax.annotate(f"{f1:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, f1),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(target_names)
ax.set_ylabel("F1-score")
ax.set_title("Per-Class F1 by Model (Independent Test)")
ax.set_ylim(0, 1.05)
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "T09_per_class_f1.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {FIGURES_DIR / 'T09_per_class_f1.png'}")


# ============================================================
# 8. Summary
# ============================================================
print("\n" + "=" * 60)
print("T09 Analysis Complete")
print("=" * 60)
print(f"Feature importance: {importance_path.resolve()}")
print(f"Figures saved to: {FIGURES_DIR.resolve()}")
print("   - T09_feature_importance.png")
print("   - T09_confusion_matrices.png")
print("   - T09_cv_vs_test_f1.png")
print("   - T09_per_class_f1.png")
print("=" * 60)