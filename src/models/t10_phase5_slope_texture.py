"""
T10 - Phase 5: Slope and Topographic Texture
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2 (Section 12)

Evaluates whether adding Slope and Topographic Texture (candidate
predictors from T03 v1.2) improves model performance, especially for
bare_land classification.

Feature sets tested (all at block_size=2000m):
    Set_E        = 26 features (no MNDWI, AWEI, IBI)   [Phase 3 baseline]
    Set_E+Slope  = 27 features
    Set_E+Tex    = 27 features
    Set_E+Both   = 28 features

Model: XGBoost with fixed T09 hyperparameters.

Methodological note on DEM source:
    T03 v1.2 specifies computing terrain derivatives at native 30m DEM
    resolution before resampling to 10m. In this implementation, we
    compute directly on the 10m DEM (data/interim/features/DEM_elevation.tif):
        1. This DEM covers the full study area (native tile may not).
        2. It is aligned with Sentinel-2 features, simplifying sampling.
        3. Slope is a scale-dependent derivative; computing at 10m provides
           more detail, which is useful for bare_land discrimination.
    For topographic texture, a 9x9 window at 10m is used to approximate the
    90m x 90m footprint specified in T03 v1.2 (3x3 at 30m). This deviation
    is documented and reported as a methodological note.

Usage:
    python src/models/t10_phase5_slope_texture.py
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
from scipy.ndimage import convolve, uniform_filter, distance_transform_edt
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

# Set E = 26 features (from Phase 3): remove MNDWI, AWEI, IBI
REMOVED_FEATURES = {"MNDWI", "AWEI", "IBI"}
SET_E = [f for f in ALL_FEATURES if f not in REMOVED_FEATURES]

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
BLOCKS_PATH = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_PATH = get_path(config, "data_processed") / "test_block_ids.json"
DEM_PATH = get_path(config, "data_interim") / "features" / "DEM_elevation.tif"
ST_CSV = get_path(config, "data_processed") / "slope_texture_features.csv"

OUTPUT_DIR = get_path(config, "experiments") / "T10" / "phase5_slope_texture"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ensure_fresh_results(OUTPUT_DIR, [DATA_PATH, ST_CSV],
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
print("T10 - Phase 5: Slope and Topographic Texture")
print("=" * 70)
print(f"Set E baseline: {len(SET_E)} features")
print(f"DEM path:       {DEM_PATH}")
print(f"Output:         {OUTPUT_DIR.resolve()}")

# ============================================================
# 2. PART A: Compute Slope and Texture (if not already computed)
# ============================================================
if not ST_CSV.exists():
    print("\n" + "-" * 70)
    print("PART A: Computing slope and topographic texture from DEM")
    print("-" * 70)

    if not DEM_PATH.exists():
        print(f"ERROR: DEM not found: {DEM_PATH}")
        sys.exit(1)

    with rasterio.open(DEM_PATH) as src:
        dem = src.read(1).astype(np.float64)
        transform = src.transform
        dem_crs = src.crs
        nodata = src.nodata
        cellsize_x = src.res[0]
        cellsize_y = src.res[1]

    print(f"DEM shape:    {dem.shape}")
    print(f"DEM CRS:      {dem_crs}")
    print(f"DEM res:      {cellsize_x:.2f} x {cellsize_y:.2f} m")
    print(f"DEM nodata:   {nodata}")

    if str(dem_crs) != "EPSG:32639":
        print(f"WARNING: DEM CRS is {dem_crs}, expected EPSG:32639")

    # Handle nodata
    if nodata is not None:
        dem = np.where(dem == nodata, np.nan, dem)

    nan_mask = np.isnan(dem)
    n_nan = int(nan_mask.sum())
    if n_nan > 0:
        print(f"DEM has {n_nan} NaN pixels, filling with nearest valid...")
        indices = distance_transform_edt(
            nan_mask, return_distances=False, return_indices=True
        )
        dem_filled = dem[tuple(indices)]
    else:
        dem_filled = dem.copy()

    # --- Compute Slope (Horn's method, matching GDAL default) ---
    print("Computing slope (Horn's algorithm)...")
    kernel_dx = np.array(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64
    ) / (8 * cellsize_x)
    kernel_dy = np.array(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64
    ) / (8 * cellsize_y)

    dz_dx = convolve(dem_filled, kernel_dx, mode="nearest")
    dz_dy = convolve(dem_filled, kernel_dy, mode="nearest")
    slope_deg = np.degrees(
        np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    ).astype(np.float32)

    print(f"Slope range: [{slope_deg.min():.2f}, {slope_deg.max():.2f}] deg")

    # --- Compute Topographic Texture (9x9 std = 90m equivalent) ---
    WINDOW = 9
    print(f"Computing topographic texture (window={WINDOW}x{WINDOW})...")
    mean = uniform_filter(dem_filled, size=WINDOW, mode="nearest")
    mean_sq = uniform_filter(dem_filled ** 2, size=WINDOW, mode="nearest")
    variance = np.maximum(mean_sq - mean ** 2, 0)
    tex_std = np.sqrt(variance).astype(np.float32)

    print(f"Texture range: [{tex_std.min():.4f}, {tex_std.max():.4f}] m")

    # --- Sample at (x, y) points ---
    print("Sampling at all points from class_table...")
    df_xy = pd.read_csv(DATA_PATH, usecols=["x", "y"])
    xs = df_xy["x"].values.astype(np.float64)
    ys = df_xy["y"].values.astype(np.float64)
    print(f"  Points: {len(xs):,}")

    inv = ~transform
    cols_f, rows_f = inv * (xs, ys)
    rows = np.clip(
        np.floor(rows_f).astype(int), 0, dem.shape[0] - 1
    )
    cols = np.clip(
        np.floor(cols_f).astype(int), 0, dem.shape[1] - 1
    )

    slope_values = slope_deg[rows, cols]
    tex_values = tex_std[rows, cols]

    df_st = pd.DataFrame({
        "x": xs,
        "y": ys,
        "Slope": slope_values,
        "Topographic_Texture": tex_values,
    })
    df_st.to_csv(ST_CSV, index=False)
    print(f"Saved: {ST_CSV.resolve()}")
    print(f"  Shape: {df_st.shape}")
    print(f"  Slope stats:  mean={df_st['Slope'].mean():.2f}, "
          f"std={df_st['Slope'].std():.2f}")
    print(f"  Texture stats: mean={df_st['Topographic_Texture'].mean():.4f}, "
          f"std={df_st['Topographic_Texture'].std():.4f}")
else:
    print(f"\nSlope/texture already computed: {ST_CSV}")
    df_st = pd.read_csv(ST_CSV)
    print(f"  Shape: {df_st.shape}")

# ============================================================
# 3. Load Full Data
# ============================================================
print("\n" + "-" * 70)
print("Loading data...")
print("-" * 70)

dtypes = {feat: "float32" for feat in SET_E}
dtypes.update({"x": "float64", "y": "float64"})
cols_to_read = ["x", "y", "class_name"] + SET_E

df = pd.read_csv(DATA_PATH, usecols=cols_to_read, dtype=dtypes)
print(f"Data loaded. Shape: {df.shape}")

# Attach Slope and Texture
df_st = pd.read_csv(ST_CSV)
if len(df) == len(df_st) and np.allclose(df["x"].values[:100], df_st["x"].values[:100]):
    df["Slope"] = df_st["Slope"].values
    df["Topographic_Texture"] = df_st["Topographic_Texture"].values
    print("Slope and Texture attached by row order (verified).")
else:
    print("WARNING: row order mismatch, merging by (x, y)...")
    df = df.merge(df_st, on=["x", "y"], how="left")

print(f"  Slope NaN count:      {df['Slope'].isna().sum()}")
print(f"  TopoTexture NaN count: {df['Topographic_Texture'].isna().sum()}")

# Drop any remaining NaN in new features
df = df.dropna(subset=["Slope", "Topographic_Texture"]).reset_index(drop=True)
print(f"  After NaN drop: {len(df):,}")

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
print(f"Points joined: {len(df_blocks):,}")

# ============================================================
# 5. Development / Test Split
# ============================================================
with open(TEST_IDS_PATH, "r") as f:
    test_meta = json.load(f)

dev_df = df_blocks[df_blocks["is_development"] == True].copy().reset_index(drop=True)
test_df = df_blocks[df_blocks["is_test"] == True].copy().reset_index(drop=True)

print(f"Development: {len(dev_df):,} samples")
print(f"Test:        {len(test_df):,} samples")

# ============================================================
# 6. Sampling
# ============================================================
def subsample_training_fold(df_train, seed=42):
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
# 7. Feature Sets to Test
# ============================================================
FEATURE_SETS = {
    "Set_E":              SET_E,
    "Set_E_plus_Slope":   SET_E + ["Slope"],
    "Set_E_plus_Tex":     SET_E + ["Topographic_Texture"],
    "Set_E_plus_Both":    SET_E + ["Slope", "Topographic_Texture"],
}

print("\nFeature sets to evaluate:")
for name, feats in FEATURE_SETS.items():
    print(f"  {name:<25}: {len(feats)} features")

# ============================================================
# 8. CV Loop
# ============================================================
n_outer = 5
n_inner = 5
outer_cv = StratifiedGroupKFold(
    n_splits=n_outer, shuffle=True, random_state=SEED
)

# Prepare labels and groups once
y_dev_all = dev_df[TARGET].map(CLASS_ID_MAP).values.astype(int)
groups_dev = dev_df["spatial_block_id"].values

fold_splits = list(outer_cv.split(
    np.zeros(len(dev_df)), y_dev_all, groups_dev
))

results_path = OUTPUT_DIR / "phase5_results.json"
if results_path.exists():
    with open(results_path, "r") as f:
        all_results = json.load(f)
    print(f"\nLoaded existing: {list(all_results.keys())}")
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

        train_classes = set(train_df[TARGET].unique())
        val_classes = set(val_df[TARGET].unique())
        if train_classes != set(CLASS_NAMES) or val_classes != set(CLASS_NAMES):
            print(f"  Fold {fold_idx + 1}: class coverage issue, skipping.")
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
        print(f"  Fold {fold_idx + 1}: F1 = {f1:.4f} "
              f"(time = {time.time() - t0:.1f}s)")

    if not fold_results:
        print(f"  No valid folds for {set_name}, skipping.")
        continue

    cv_scores = [fr["f1_macro"] for fr in fold_results]
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))
    print(f"  CV Macro F1: {cv_mean:.4f} +/- {cv_std:.4f}")

    # Final fit + test
    dev_sub = subsample_training_fold(dev_df, seed=SEED)
    X_final = dev_sub[feature_list].values
    y_final = dev_sub[TARGET].map(CLASS_ID_MAP).values.astype(int)

    final_model = XGBClassifier(**XGB_PARAMS)
    final_model.fit(X_final, y_final)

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

    per_class_f1 = {cls: float(report[cls]["f1-score"]) for cls in CLASS_NAMES}

    print(f"  Test Macro F1: {test_metrics['test_f1_macro']:.4f}")
    print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"  Per-class F1:")
    for cls, v in per_class_f1.items():
        print(f"    {cls:<12}: {v:.4f}")

    all_results[set_name] = {
        "n_features": len(feature_list),
        "features": feature_list,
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

    joblib.dump(final_model, OUTPUT_DIR / f"{set_name}_model.joblib")
    print(f"  Saved: {set_name}")

# ============================================================
# 9. Summary
# ============================================================
print("\n" + "=" * 70)
print("PHASE 5 SUMMARY")
print("=" * 70)

base_cv = all_results.get("Set_E", {}).get("cv_mean_f1_macro", 0)
base_test = all_results.get("Set_E", {}).get("test_metrics", {}).get("test_f1_macro", 0)
base_bare = all_results.get("Set_E", {}).get("per_class_f1", {}).get("bare_land", 0)

print(f"{'Set':<22} {'#Feat':<7} {'CV F1':<10} {'Delta':<10} "
      f"{'Test F1':<10} {'Delta':<10} {'Bare_F1':<10}")
print("-" * 90)

for set_name in ["Set_E", "Set_E_plus_Slope", "Set_E_plus_Tex", "Set_E_plus_Both"]:
    if set_name not in all_results:
        continue
    r = all_results[set_name]
    cv_d = r["cv_mean_f1_macro"] - base_cv
    test_d = r["test_metrics"]["test_f1_macro"] - base_test
    bare = r["per_class_f1"].get("bare_land", 0)
    print(f"{set_name:<22} "
          f"{r['n_features']:<7} "
          f"{r['cv_mean_f1_macro']:<10.4f} "
          f"{cv_d:+.4f}    "
          f"{r['test_metrics']['test_f1_macro']:<10.4f} "
          f"{test_d:+.4f}    "
          f"{bare:<10.4f}")

print("=" * 70)

# Decision rule per T03 v1.2
if "Set_E_plus_Both" in all_results:
    both = all_results["Set_E_plus_Both"]
    cv_improvement = both["cv_mean_f1_macro"] - base_cv
    test_improvement = both["test_metrics"]["test_f1_macro"] - base_test
    bare_improvement = both["per_class_f1"]["bare_land"] - base_bare

    print("\n" + "=" * 70)
    print("DECISION RULE (T03 v1.2 Section 9)")
    print("=" * 70)
    print(f"CV improvement from adding both features: {cv_improvement:+.4f}")
    print(f"Test improvement:                          {test_improvement:+.4f}")
    print(f"Bare_land F1 improvement:                  {bare_improvement:+.4f}")

    # LEAKAGE FIX: the decision must not use the independent test set.
    # The original rule also used the test-set Bare_land F1 improvement.
    # Test-set deltas are printed for information only.
    threshold = 0.02
    if cv_improvement > threshold:
        print(f"\nDECISION: ADOPT Slope + Topographic Texture")
        print(f"  (CV improvement {cv_improvement:+.4f} > {threshold})")
    else:
        print(f"\nDECISION (pre-registered, CV only): REJECT Slope + Topographic Texture")
        print(f"  (CV improvement {cv_improvement:+.4f} <= {threshold})")
        print("  NOTE: the original study adopted the features after a post-hoc")
        print("  paired t-test on the 5 outer folds; this is a documented protocol")
        print("  deviation. The folds are spatially autocorrelated and not")
        print("  independent, so treat that test as exploratory.")
    print("  (Informational, test set not used for the decision: "
          f"test {test_improvement:+.4f}, bare_land {bare_improvement:+.4f})")
    print("=" * 70)

print(f"\nAll results: {results_path.resolve()}")
