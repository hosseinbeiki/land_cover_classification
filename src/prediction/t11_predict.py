"""
T11 - Full Study Area Prediction
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2

Applies the final XGBoost model (F28_Tex21, seed=42) to the entire
study area to produce the final land-cover classification map.

Usage:
    python src/prediction/t11_predict.py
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
from rasterio.features import geometry_mask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[2]))
# IMPORTANT: use load_config (not load_and_validate) because config_final.yaml
# intentionally differs from T03 v1.2 (28 features, no "experiment" section).
from src.utils.config import load_config, get_path

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/config.yaml"
config = load_config(CONFIG_PATH)
TARGET = config["target"]["name"]
CLASS_NAMES = config["target"]["classes"]
FEATURES = list(config["features"]["feature_names"])
SEED = config["project"]["random_seed"]

CLASS_ID_TO_NAME = {
    0: "water",
    1: "vegetation",
    2: "built_up",
    3: "bare_land",
}

DATA_INTERIM = get_path(config, "data_interim") / "features"
DEM_PATH = DATA_INTERIM / "DEM_elevation.tif"
STUDY_AREA = get_path(config, "data_raw") / "study_area" / "tehran_boundary.gpkg"
MODEL_PATH = get_path(config, "experiments") / "T10_Model" / "XGBoost_model.joblib"

OUTPUT_DIR = get_path(config, "experiments") / "T11_Prediction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = get_path(config, "figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_ROWS = 256
TILE_SIZE = 256  # Must be a multiple of 16

print("=" * 72)
print("T11 - Full Study Area Prediction")
print("=" * 72)
print(f"Model:        {MODEL_PATH}")
print(f"DEM:          {DEM_PATH}")
print(f"Study area:   {STUDY_AREA}")
print(f"Output:       {OUTPUT_DIR.resolve()}")
print(f"Features:     {len(FEATURES)}")
for i, f in enumerate(FEATURES, 1):
    print(f"  {i:>2}. {f}")

if not MODEL_PATH.exists():
    print(f"ERROR: Model not found: {MODEL_PATH}")
    sys.exit(1)

model = joblib.load(MODEL_PATH)
print(f"\nModel loaded: {type(model).__name__}")

# ============================================================
# 2. Reference raster
# ============================================================
print("\nOpening reference raster (DEM)...")
with rasterio.open(DEM_PATH) as src:
    ref_profile = src.profile.copy()
    ref_shape = (src.height, src.width)
    ref_transform = src.transform
    ref_crs = src.crs
    ref_nodata = src.nodata

print(f"  Shape:     {ref_shape}")
print(f"  CRS:       {ref_crs}")
print(f"  Transform: {ref_transform}")
print(f"  NoData:    {ref_nodata}")


def compute_slope_and_tex21(dem_path):
    """Compute Slope and Topo_Tex_21 from DEM."""
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float64)
        nodata = src.nodata
        cellsize = src.res[0]

    if nodata is not None:
        dem = np.where(dem == nodata, np.nan, dem)

    nan_mask = np.isnan(dem)
    if nan_mask.sum() > 0:
        indices = distance_transform_edt(nan_mask, return_distances=False,
                                         return_indices=True)
        dem = dem[tuple(indices)]

    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / (8 * cellsize)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / (8 * cellsize)
    dz_dx = convolve(dem, kx, mode="nearest")
    dz_dy = convolve(dem, ky, mode="nearest")
    slope = np.degrees(np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))).astype(np.float32)

    W = 21
    mean = uniform_filter(dem, size=W, mode="nearest")
    mean_sq = uniform_filter(dem ** 2, size=W, mode="nearest")
    var = np.maximum(mean_sq - mean ** 2, 0)
    tex = np.sqrt(var).astype(np.float32)

    return slope, tex


SLOPE_PATH = DATA_INTERIM / "Slope.tif"
TEX21_PATH = DATA_INTERIM / "Topo_Tex_21.tif"

if not SLOPE_PATH.exists() or not TEX21_PATH.exists():
    print("\nComputing Slope and Topo_Tex_21 from DEM...")
    t0 = time.time()
    slope_arr, tex_arr = compute_slope_and_tex21(DEM_PATH)
    print(f"  Computed in {time.time() - t0:.1f}s")

    for arr, path, name in [
        (slope_arr, SLOPE_PATH, "Slope"),
        (tex_arr, TEX21_PATH, "Topo_Tex_21"),
    ]:
        # Build a fresh profile from scratch to avoid inherited block sizes
        profile = {
            "driver": "GTiff",
            "dtype": "float32",
            "count": 1,
            "width": ref_shape[1],
            "height": ref_shape[0],
            "crs": ref_crs,
            "transform": ref_transform,
            "nodata": -9999.0,
            "compress": "lzw",
            "tiled": True,
            "blockxsize": TILE_SIZE,   # Explicit: 256 (multiple of 16)
            "blockysize": TILE_SIZE,
        }
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(arr, 1)
        print(f"  Saved: {path.name}")
else:
    print(f"\nSlope/Tex21 rasters already exist.")
    print(f"  Slope:     {SLOPE_PATH}")
    print(f"  Tex21:     {TEX21_PATH}")

# ============================================================
# 3. Raster path mapping
# ============================================================
FEATURE_RASTER_PATHS = {}
for feat in FEATURES:
    if feat == "Slope":
        FEATURE_RASTER_PATHS[feat] = SLOPE_PATH
    elif feat == "Topo_Tex_21":
        FEATURE_RASTER_PATHS[feat] = TEX21_PATH
    else:
        p = DATA_INTERIM / f"{feat}.tif"
        if not p.exists():
            print(f"ERROR: Missing feature raster: {p}")
            sys.exit(1)
        FEATURE_RASTER_PATHS[feat] = p

print(f"\nAll {len(FEATURES)} feature rasters present.")

print("\nVerifying alignment...")
for feat in FEATURES:
    with rasterio.open(FEATURE_RASTER_PATHS[feat]) as src:
        if (src.height, src.width) != ref_shape:
            print(f"  WARNING: {feat} shape {src.height}x{src.width} "
                  f"!= reference {ref_shape}")
        if str(src.crs) != str(ref_crs):
            print(f"  WARNING: {feat} CRS {src.crs} != {ref_crs}")
        if src.transform != ref_transform:
            print(f"  WARNING: {feat} transform differs from reference")

print("  Alignment check complete.")

# ============================================================
# 4. Study area mask
# ============================================================
print("\nBuilding study area mask...")
study_area_gdf = gpd.read_file(STUDY_AREA)
if str(study_area_gdf.crs) != str(ref_crs):
    study_area_gdf = study_area_gdf.to_crs(ref_crs)

study_mask = geometry_mask(
    study_area_gdf.geometry,
    out_shape=ref_shape,
    transform=ref_transform,
    invert=True,
)
print(f"  Study area pixels: {int(study_mask.sum()):,}")
print(f"  Total pixels:      {ref_shape[0] * ref_shape[1]:,}")

# ============================================================
# 5. Prepare output rasters
# ============================================================
MAPS_DIR = get_path(config, "results") / "maps"
MAPS_DIR.mkdir(parents=True, exist_ok=True)
class_map_path = MAPS_DIR / "landcover_map.tif"
conf_map_path = MAPS_DIR / "confidence_map.tif"

def build_out_profile():
    """Build a clean profile for output rasters."""
    return {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "width": ref_shape[1],
        "height": ref_shape[0],
        "crs": ref_crs,
        "transform": ref_transform,
        "nodata": 255,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": TILE_SIZE,
        "blockysize": TILE_SIZE,
    }

class_dst = rasterio.open(class_map_path, "w", **build_out_profile())
conf_dst = rasterio.open(conf_map_path, "w", **build_out_profile())

# ============================================================
# 6. Chunk-wise prediction
# ============================================================
print("\n" + "=" * 72)
print("Chunk-wise prediction")
print("=" * 72)
print(f"Chunk size: {CHUNK_ROWS} rows")
print(f"Total chunks: {(ref_shape[0] + CHUNK_ROWS - 1) // CHUNK_ROWS}")

log_lines = []
log_lines.append(f"T11 Prediction Log")
log_lines.append(f"Model: {MODEL_PATH}")
log_lines.append(f"DEM: {DEM_PATH}")
log_lines.append(f"Shape: {ref_shape}")
log_lines.append(f"Chunk rows: {CHUNK_ROWS}")
log_lines.append(f"Features: {FEATURES}")
log_lines.append("")

feature_sources = {
    feat: rasterio.open(path)
    for feat, path in FEATURE_RASTER_PATHS.items()
}

t_start = time.time()
n_chunks = (ref_shape[0] + CHUNK_ROWS - 1) // CHUNK_ROWS

for chunk_idx in range(n_chunks):
    row_start = chunk_idx * CHUNK_ROWS
    row_end = min(row_start + CHUNK_ROWS, ref_shape[0])
    n_rows = row_end - row_start
    if n_rows <= 0:
        continue

    t0 = time.time()
    window = rasterio.windows.Window(0, row_start, ref_shape[1], n_rows)

    stack = np.empty((n_rows * ref_shape[1], len(FEATURES)), dtype=np.float32)
    valid_mask = np.ones(n_rows * ref_shape[1], dtype=bool)

    for i, feat in enumerate(FEATURES):
        src = feature_sources[feat]
        data = src.read(1, window=window).astype(np.float32)
        if src.nodata is not None:
            data = np.where(data == src.nodata, np.nan, data)
        flat = data.reshape(-1)
        stack[:, i] = flat
        valid_mask &= ~np.isnan(flat)

    mask_chunk = study_mask[row_start:row_end, :].reshape(-1)
    valid_mask &= mask_chunk

    n_valid = int(valid_mask.sum())
    n_total = len(valid_mask)

    if n_valid == 0:
        class_out = np.full(n_rows * ref_shape[1], 255, dtype=np.uint8)
        conf_out = np.full(n_rows * ref_shape[1], 255, dtype=np.uint8)
    else:
        X_valid = stack[valid_mask]
        proba = model.predict_proba(X_valid)
        pred_class = np.argmax(proba, axis=1).astype(np.uint8)
        conf = (np.max(proba, axis=1) * 100).astype(np.uint8)

        class_out = np.full(n_rows * ref_shape[1], 255, dtype=np.uint8)
        conf_out = np.full(n_rows * ref_shape[1], 255, dtype=np.uint8)
        class_out[valid_mask] = pred_class
        conf_out[valid_mask] = conf

    class_dst.write(class_out.reshape(n_rows, ref_shape[1]), 1, window=window)
    conf_dst.write(conf_out.reshape(n_rows, ref_shape[1]), 1, window=window)

    elapsed = time.time() - t0
    msg = (f"Chunk {chunk_idx + 1}/{n_chunks}: rows {row_start}-{row_end-1} | "
           f"valid {n_valid}/{n_total} ({100*n_valid/n_total:.1f}%) | "
           f"time {elapsed:.1f}s")
    print(msg)
    log_lines.append(msg)

for src in feature_sources.values():
    src.close()
class_dst.close()
conf_dst.close()

total_time = time.time() - t_start
summary = f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f} min)"
print(summary)
log_lines.append(summary)

# ============================================================
# 7. Class Statistics
# ============================================================
print("\n" + "=" * 72)
print("Computing class statistics")
print("=" * 72)

with rasterio.open(class_map_path) as src:
    class_arr = src.read(1)
    pixel_area_m2 = abs(src.transform.a * src.transform.e)

valid_classes = class_arr[class_arr != 255]
total_valid = len(valid_classes)
total_area_km2 = total_valid * pixel_area_m2 / 1e6

unique, counts = np.unique(valid_classes, return_counts=True)
stats_rows = []
for cls_id, count in zip(unique, counts):
    cls_name = CLASS_ID_TO_NAME.get(int(cls_id), f"unknown_{cls_id}")
    area_km2 = count * pixel_area_m2 / 1e6
    pct = 100 * count / total_valid
    stats_rows.append({
        "class_id": int(cls_id),
        "class_name": cls_name,
        "pixel_count": int(count),
        "area_km2": round(area_km2, 4),
        "percentage": round(pct, 4),
    })

stats_df = pd.DataFrame(stats_rows).sort_values("class_id")
stats_df.to_csv(OUTPUT_DIR / "class_statistics.csv", index=False)

print(f"\nTotal valid pixels: {total_valid:,}")
print(f"Total classified area: {total_area_km2:.2f} km2")
print(f"\n{'Class':<15} {'Pixels':<12} {'Area (km2)':<12} {'Percentage':<10}")
print("-" * 55)
for row in stats_rows:
    print(f"{row['class_name']:<15} "
          f"{row['pixel_count']:<12,} "
          f"{row['area_km2']:<12.2f} "
          f"{row['percentage']:<10.2f}")

log_lines.append("\nClass Statistics:")
log_lines.append(f"{'Class':<15} {'Pixels':<12} {'Area (km2)':<12} {'Pct':<10}")
for row in stats_rows:
    log_lines.append(
        f"{row['class_name']:<15} {row['pixel_count']:<12,} "
        f"{row['area_km2']:<12.2f} {row['percentage']:<10.2f}"
    )

# ============================================================
# 8. Confidence Statistics
# ============================================================
print("\n" + "=" * 72)
print("Confidence statistics")
print("=" * 72)

with rasterio.open(conf_map_path) as src:
    conf_arr = src.read(1)
    conf_valid = conf_arr[conf_arr != 255]

print(f"Confidence mean:   {conf_valid.mean():.2f}")
print(f"Confidence median: {np.median(conf_valid):.2f}")
print(f"Confidence p5:     {np.percentile(conf_valid, 5):.2f}")
print(f"Confidence p95:    {np.percentile(conf_valid, 95):.2f}")

log_lines.append("\nConfidence Statistics:")
log_lines.append(f"  Mean:   {conf_valid.mean():.2f}")
log_lines.append(f"  Median: {np.median(conf_valid):.2f}")
log_lines.append(f"  p5:     {np.percentile(conf_valid, 5):.2f}")
log_lines.append(f"  p95:    {np.percentile(conf_valid, 95):.2f}")

# ============================================================
# 9. Preview image
# ============================================================
print("\nGenerating preview image...")

class_colors = {
    0: (0, 80, 200),
    1: (34, 139, 34),
    2: (178, 34, 34),
    3: (210, 180, 140),
}
nodata_color = (245, 245, 245)

rgb = np.full((*class_arr.shape, 3), nodata_color, dtype=np.uint8)
for cls_id, color in class_colors.items():
    rgb[class_arr == cls_id] = color

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

axes[0].imshow(rgb)
axes[0].set_title("T11 - Land Cover Map (2000m block, F28_Tex21)")
axes[0].axis("off")

conf_masked = np.ma.masked_where(conf_arr == 255, conf_arr)
im = axes[1].imshow(conf_masked, cmap="viridis", vmin=0, vmax=100)
axes[1].set_title("T11 - Prediction Confidence (%)")
axes[1].axis("off")
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

plt.tight_layout()
preview_path = OUTPUT_DIR / "landcover_preview.png"
plt.savefig(preview_path, dpi=120, bbox_inches="tight")
plt.close()
print(f"  Saved: {preview_path}")

figure_path = FIGURES_DIR / "T11_landcover_preview.png"
plt.figure(figsize=(10, 8))
plt.imshow(rgb)
plt.title("T11 - Land Cover Map")
plt.axis("off")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=np.array(class_colors[0]) / 255, label="Water"),
    Patch(facecolor=np.array(class_colors[1]) / 255, label="Vegetation"),
    Patch(facecolor=np.array(class_colors[2]) / 255, label="Built-up"),
    Patch(facecolor=np.array(class_colors[3]) / 255, label="Bare land"),
]
plt.legend(handles=legend_elements, loc="lower right", fontsize=11)
plt.tight_layout()
plt.savefig(figure_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {figure_path}")

# ============================================================
# 10. Save log
# ============================================================
log_path = OUTPUT_DIR / "prediction_log.txt"
with open(log_path, "w") as f:
    f.write("\n".join(log_lines))
print(f"\n  Saved: {log_path}")

# ============================================================
# 11. Final summary
# ============================================================
print("\n" + "=" * 72)
print("T11 PREDICTION COMPLETE")
print("=" * 72)
print(f"\nOutputs in {OUTPUT_DIR.resolve()}:")
print(f"  landcover_map.tif      (uint8: 0=water, 1=veg, 2=built, 3=bare, 255=NoData)")
print(f"  confidence_map.tif     (uint8: 0-100)")
print(f"  landcover_preview.png")
print(f"  class_statistics.csv")
print(f"  prediction_log.txt")
print(f"\nTotal valid pixels: {total_valid:,}")
print(f"Total classified area: {total_area_km2:.2f} km2")
print(f"Mean confidence: {conf_valid.mean():.2f}%")
print(f"\nReady for T12 (manuscript preparation).")
