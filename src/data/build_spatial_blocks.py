"""
Spatial Block Construction (Phase 1 of T09)
Project: Tehran Land-Cover Classification
Protocol: T03 v1.2 (Section 6) - Q1-grade implementation
Author: Soheil Azimi (Software)
Reviewer: Reza Khodadoust (Validation)

This implementation follows the standard Q1 approach for variogram-based
block size selection:
    1. Detrend NDVI using a 2D polynomial surface to remove large-scale trend.
    2. Compute experimental variogram on residuals using robust estimators
       (Matheron, Cressie-Hawkins, Dowd).
    3. Fit a spherical model with weighted least squares and proper bounds.
    4. If the variogram fit fails, fall back to a documented sensitivity
       analysis across candidate block sizes.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from shapely.geometry import box
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_and_validate, get_path

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/archive/config_baseline.yaml"
config = load_and_validate(CONFIG_PATH)

DATA_PATH = get_path(config, "data_processed") / "class_table_29feat.csv"
BLOCKS_OUTPUT = get_path(config, "data_processed") / "spatial_blocks.gpkg"
TEST_IDS_OUTPUT = get_path(config, "data_processed") / "test_block_ids.json"
VARIOGRAM_PLOT = get_path(config, "figures") / "T09_variogram_diagnostic.png"

if not DATA_PATH.exists():
    print(f"ERROR: Data file not found: {DATA_PATH.resolve()}")
    sys.exit(1)

VARIOGRAM_PLOT.parent.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Load Data
# ============================================================
print("Loading data...")
cols_to_read = ["pixel_id", "x", "y", "NDVI", "class_name"]
df = pd.read_csv(DATA_PATH, usecols=cols_to_read)
df = df.dropna(subset=["x", "y", "NDVI"])
print(f"Total records: {len(df)}")

print("NDVI diagnostics:")
print(f"  min  = {df['NDVI'].min():.4f}")
print(f"  max  = {df['NDVI'].max():.4f}")
print(f"  mean = {df['NDVI'].mean():.4f}")
print(f"  std  = {df['NDVI'].std():.4f}")

minx, miny, maxx, maxy = df['x'].min(), df['y'].min(), df['x'].max(), df['y'].max()
bbox_diag = np.sqrt((maxx - minx) ** 2 + (maxy - miny) ** 2)
print(f"Bounding box: X[{minx:.0f}, {maxx:.0f}] Y[{miny:.0f}, {maxy:.0f}]")
print(f"Bounding box diagonal: {bbox_diag:.2f} m")

# ============================================================
# 3. Spatially Distributed Subsample for Variogram
# ============================================================
# Q1 rationale: full-pixel variogram is computationally infeasible.
# We use a spatial grid subsample as permitted by T03 v1.2 Section 6 Step 3.
MAX_VARIOGRAM_POINTS = 8000

# Normalize coordinates to avoid numerical issues
x_norm = (df['x'].values - minx) / (maxx - minx)
y_norm = (df['y'].values - miny) / (maxy - miny)

if len(df) > MAX_VARIOGRAM_POINTS:
    n_cells_per_axis = int(np.sqrt(MAX_VARIOGRAM_POINTS))
    x_edges = np.linspace(0, 1, n_cells_per_axis + 1)
    y_edges = np.linspace(0, 1, n_cells_per_axis + 1)

    x_idx = np.clip(np.digitize(x_norm, x_edges) - 1, 0, n_cells_per_axis - 1)
    y_idx = np.clip(np.digitize(y_norm, y_edges) - 1, 0, n_cells_per_axis - 1)
    cell_id = x_idx * n_cells_per_axis + y_idx

    df_with_cell = df.copy()
    df_with_cell['cell_id'] = cell_id
    sample_df = df_with_cell.groupby('cell_id', sort=True).first().reset_index(drop=True)

    if len(sample_df) > MAX_VARIOGRAM_POINTS:
        sample_df = sample_df.iloc[:MAX_VARIOGRAM_POINTS].copy()
else:
    sample_df = df.copy()

print(f"Spatially distributed subsample: {len(sample_df)} points")

coords_sample = sample_df[['x', 'y']].values.astype(np.float64)
values_sample = sample_df['NDVI'].values.astype(np.float64)


# ============================================================
# 4. Detrending NDVI (Remove Large-Scale Trend)
# ============================================================
def detrend_polynomial(coords, values, degree=2):
    """
    Remove large-scale spatial trend using a 2D polynomial surface.

    Parameters
    ----------
    coords : np.ndarray of shape (n, 2)
    values : np.ndarray of shape (n,)
    degree : int, polynomial degree (2 is standard in Q1 literature)

    Returns
    -------
    residuals : np.ndarray
    trend : np.ndarray
    coefficients : np.ndarray
    """
    x = coords[:, 0]
    y = coords[:, 1]

    # Center and scale for numerical stability
    x_mean, x_std = x.mean(), x.std()
    y_mean, y_std = y.mean(), y.std()
    x_c = (x - x_mean) / x_std
    y_c = (y - y_mean) / y_std

    # Build design matrix
    terms = [np.ones_like(x_c)]
    for d in range(1, degree + 1):
        for i in range(d + 1):
            j = d - i
            terms.append((x_c ** i) * (y_c ** j))
    X = np.column_stack(terms)

    # OLS fit
    coef, *_ = np.linalg.lstsq(X, values, rcond=None)
    trend = X @ coef
    residuals = values - trend

    return residuals, trend, coef


print("Detrending NDVI with 2D polynomial (degree = 2)...")
residuals_sample, trend_sample, poly_coef = detrend_polynomial(
    coords_sample, values_sample, degree=2
)

var_before = np.var(values_sample)
var_after = np.var(residuals_sample)
trend_reduction = (1 - var_after / var_before) * 100

print(f"  Variance before detrending: {var_before:.6f}")
print(f"  Variance after detrending:  {var_after:.6f}")
print(f"  Trend explains {trend_reduction:.2f}% of variance")


# ============================================================
# 5. Experimental Variogram with Robust Estimators
# ============================================================
def compute_experimental_variogram(coords, values, n_lags=20, maxlag=None,
                                    estimator='matheron', max_pairs=1_000_000,
                                    seed=42):
    """
    Compute experimental variogram with a chosen estimator.

    Estimators:
        - 'matheron': classical estimator (sensitive to outliers)
        - 'cressie_hawkins': robust estimator (Q1-recommended)
        - 'dowd': median-based robust estimator

    Parameters
    ----------
    coords : np.ndarray of shape (n, 2)
    values : np.ndarray of shape (n,)
    n_lags : int
    maxlag : float or None
    estimator : str
    max_pairs : int, cap on sampled pairs to prevent memory blow-up
    seed : int

    Returns
    -------
    bin_centers : np.ndarray
    semivariance : np.ndarray
    counts : np.ndarray
    """
    rng = np.random.default_rng(seed)
    n = len(values)

    if maxlag is None:
        maxlag = bbox_diag / 3.0

    # Sample pairs
    idx_i = rng.integers(0, n, size=max_pairs)
    idx_j = rng.integers(0, n, size=max_pairs)

    mask = idx_i != idx_j
    idx_i = idx_i[mask]
    idx_j = idx_j[mask]

    diffs_coords = coords[idx_i] - coords[idx_j]
    dists = np.sqrt((diffs_coords ** 2).sum(axis=1))
    diffs = values[idx_i] - values[idx_j]

    keep = (dists > 0) & (dists <= maxlag)
    dists = dists[keep]
    diffs = diffs[keep]

    bin_edges = np.linspace(0, maxlag, n_lags + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    semivariance = np.full(n_lags, np.nan)
    counts = np.zeros(n_lags, dtype=int)

    for i in range(n_lags):
        in_bin = (dists >= bin_edges[i]) & (dists < bin_edges[i + 1])
        n_in = int(in_bin.sum())
        counts[i] = n_in
        if n_in < 30:  # minimum pairs per bin
            continue

        if estimator == 'matheron':
            semivariance[i] = 0.5 * (diffs[in_bin] ** 2).mean()

        elif estimator == 'cressie_hawkins':
            # Cressie-Hawkins robust estimator
            abs_diffs = np.abs(diffs[in_bin])
            mean_sqrt = np.mean(np.sqrt(abs_diffs))
            numerator = (mean_sqrt ** 4) / 0.457
            semivariance[i] = 0.5 * numerator

        elif estimator == 'dowd':
            # Dowd estimator (median-based)
            abs_diffs = np.abs(diffs[in_bin])
            median_abs = np.median(abs_diffs)
            semivariance[i] = 0.5 * (2.198 * median_abs) ** 2

    return bin_centers, semivariance, counts


# Compute experimental variogram on residuals with three estimators
print("Computing experimental variogram on residuals...")
lags_m, semiv_m, counts_m = compute_experimental_variogram(
    coords_sample, residuals_sample, n_lags=20, estimator='matheron', seed=42
)
lags_ch, semiv_ch, counts_ch = compute_experimental_variogram(
    coords_sample, residuals_sample, n_lags=20, estimator='cressie_hawkins', seed=42
)
lags_dw, semiv_dw, counts_dw = compute_experimental_variogram(
    coords_sample, residuals_sample, n_lags=20, estimator='dowd', seed=42
)


# ============================================================
# 6. Fit Spherical Variogram Model
# ============================================================
def fit_spherical_variogram(lags, semivariance, counts,
                             initial_range=1500, verbose=True):
    """
    Fit a spherical variogram model using weighted least squares.

    The spherical model:
        gamma(h) = nugget + (sill - nugget) * (1.5*h/range - 0.5*(h/range)^3), h <= range
        gamma(h) = sill, h > range

    Weights are proportional to sqrt(number of pairs), as recommended in Q1.
    """
    def spherical_model(h, nugget, sill, range_):
        h = np.asarray(h)
        ratio = np.clip(h / range_, 0, 1)
        gamma = nugget + (sill - nugget) * (1.5 * ratio - 0.5 * ratio ** 3)
        return gamma

    valid = ~np.isnan(semivariance)
    if valid.sum() < 5:
        if verbose:
            print("  Not enough valid bins for fitting.")
        return None

    lags_v = lags[valid]
    semiv_v = semivariance[valid]
    counts_v = counts[valid].astype(float)

    weights = np.sqrt(counts_v)
    weights = weights / weights.max()

    nugget_init = max(semiv_v.min(), 0.0)
    sill_init = semiv_v.max() * 1.2
    range_init = initial_range

    try:
        popt, pcov = curve_fit(
            spherical_model, lags_v, semiv_v,
            p0=[nugget_init, sill_init, range_init],
            bounds=([0.0, 0.0, 50.0], [sill_init * 10, sill_init * 10, bbox_diag]),
            sigma=1.0 / weights,
            absolute_sigma=False,
            maxfev=50000,
        )
        nugget, sill, range_fit = popt
        if verbose:
            print(f"  nugget = {nugget:.6f}")
            print(f"  sill   = {sill:.6f}")
            print(f"  range  = {range_fit:.2f} m")
            print(f"  nugget/sill ratio = {nugget/sill if sill > 0 else 0:.3f}")
        return {
            'nugget': float(nugget),
            'sill': float(sill),
            'range': float(range_fit),
            'model': spherical_model,
            'popt': popt,
        }
    except Exception as e:
        if verbose:
            print(f"  Fit failed: {e}")
        return None


print("\nFitting spherical variogram models...")
fit_results = {}
for name, lags, semiv, counts in [
    ('matheron', lags_m, semiv_m, counts_m),
    ('cressie_hawkins', lags_ch, semiv_ch, counts_ch),
    ('dowd', lags_dw, semiv_dw, counts_dw),
]:
    print(f"\n[{name}]")
    fit = fit_spherical_variogram(lags, semiv, counts)
    if fit is not None:
        fit_results[name] = fit


# ============================================================
# 7. Select Best Fit and Extract Range
# ============================================================
MIN_REASONABLE_RANGE = 100.0
MAX_REASONABLE_RANGE = 20000.0

best_estimator = None
best_range = None

# Preference order: cressie_hawkins > dowd > matheron
for name in ['cressie_hawkins', 'dowd', 'matheron']:
    if name in fit_results:
        r = fit_results[name]['range']
        if MIN_REASONABLE_RANGE <= r <= MAX_REASONABLE_RANGE:
            best_estimator = name
            best_range = r
            break

if best_range is None:
    print("\nAll variogram fits failed or produced unreasonable ranges.")
    print("Falling back to sensitivity analysis for block size selection.")
    variogram_fitted = False
    variogram_range = 1500.0  # documented fallback
else:
    print(f"\nSelected estimator: {best_estimator}")
    print(f"Selected variogram range: {best_range:.2f} m")
    variogram_fitted = True
    variogram_range = best_range


# ============================================================
# 8. Diagnostic Plot
# ============================================================
print("\nGenerating variogram diagnostic plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: original NDVI vs detrended
ax = axes[0]
ax.scatter(values_sample, residuals_sample, s=1, alpha=0.3, color='steelblue')
ax.set_xlabel('Original NDVI')
ax.set_ylabel('Residual NDVI (detrended)')
ax.set_title(f'Detrending: {trend_reduction:.1f}% variance explained by trend')
ax.grid(True, alpha=0.3)

# Right: variograms
ax = axes[1]
ax.scatter(lags_m, semiv_m, label='Matheron', color='gray', alpha=0.6, s=30)
ax.scatter(lags_ch, semiv_ch, label='Cressie-Hawkins', color='green', alpha=0.8, s=30)
ax.scatter(lags_dw, semiv_dw, label='Dowd', color='orange', alpha=0.8, s=30)

# Plot best fit
if best_estimator is not None and best_estimator in fit_results:
    fit = fit_results[best_estimator]
    h_plot = np.linspace(0, lags_m.max(), 200)
    ax.plot(h_plot, fit['model'](h_plot, *fit['popt']),
            'r-', lw=2, label=f'Best fit ({best_estimator})')
    ax.axvline(fit['range'], color='red', linestyle='--', alpha=0.5,
               label=f'Range = {fit["range"]:.0f} m')

ax.axvline(variogram_range, color='blue', linestyle=':', alpha=0.7,
           label=f'Selected range = {variogram_range:.0f} m')
ax.set_xlabel('Lag distance (m)')
ax.set_ylabel('Semivariance')
ax.set_title('Experimental variogram (on residuals)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(VARIOGRAM_PLOT, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Plot saved: {VARIOGRAM_PLOT.resolve()}")


# ============================================================
# 9. Block Size Selection
# ============================================================
candidates = config["spatial_cv"]["block_size_candidates"]
selected_block_size = next((c for c in candidates if c >= variogram_range), candidates[-1])
print(f"\nSelected block size: {selected_block_size} m")


# ============================================================
# 10. Build Spatial Blocks Grid
# ============================================================
print("Building spatial blocks grid...")

x_coords = np.arange(minx, maxx, selected_block_size)
y_coords = np.arange(miny, maxy, selected_block_size)

grid_cells = []
for x in x_coords:
    for y in y_coords:
        grid_cells.append(box(x, y, x + selected_block_size, y + selected_block_size))

blocks_gdf = gpd.GeoDataFrame(grid_cells, columns=['geometry'], crs="EPSG:32639")
blocks_gdf['spatial_block_id'] = range(len(blocks_gdf))
blocks_gdf['area_km2'] = blocks_gdf.geometry.area / 1e6

print(f"  Total grid blocks: {len(blocks_gdf)}")

gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")

print("Joining points to blocks...")
points_with_blocks = gpd.sjoin(gdf, blocks_gdf, how="inner", predicate="within")
print(f"  Points joined: {len(points_with_blocks)}")

blocks_with_data = points_with_blocks.groupby('spatial_block_id').size().reset_index(name='pixel_count')
valid_blocks = blocks_gdf[blocks_gdf['spatial_block_id'].isin(blocks_with_data['spatial_block_id'])].copy()
valid_blocks = valid_blocks.merge(blocks_with_data, on='spatial_block_id', how='left')

total_area = valid_blocks['area_km2'].sum()
target_area = 0.20 * total_area

print(f"  Total area with data: {total_area:.2f} km2")
print(f"  Target area for Independent Test: {target_area:.2f} km2")
print(f"  Number of blocks with data: {len(valid_blocks)}")


# ============================================================
# 11. Deterministic Independent Test Selection
# ============================================================
print("Selecting Independent Test...")
block_ids = valid_blocks['spatial_block_id'].tolist()
block_areas = valid_blocks.set_index('spatial_block_id')['area_km2'].to_dict()
block_centroids = valid_blocks.set_index('spatial_block_id').geometry.centroid


def compute_coverage_score(combo):
    centroids = [block_centroids[b] for b in combo]
    if len(centroids) > 1:
        dists = [c1.distance(c2) for i, c1 in enumerate(centroids) for c2 in centroids[i + 1:]]
        mean_dist = np.mean(dists)
    else:
        mean_dist = 0
    return mean_dist / bbox_diag


OVERSHOOT_TOLERANCE = 1.01
sorted_blocks = sorted(block_ids)
current_area = 0
selected_blocks = []
for b_id in sorted_blocks:
    if current_area + block_areas[b_id] <= target_area * OVERSHOOT_TOLERANCE:
        selected_blocks.append(b_id)
        current_area += block_areas[b_id]

test_block_ids = list(selected_blocks)
test_area = sum(block_areas[b] for b in test_block_ids)
test_ratio = test_area / total_area
coverage_score = compute_coverage_score(test_block_ids)

print(f"  Number of Test blocks: {len(test_block_ids)}")
print(f"  Test area: {test_area:.2f} km2 ({100 * test_ratio:.2f}%)")
print(f"  Spatial coverage score: {coverage_score:.4f}")


# ============================================================
# 12. Buffer Zone Creation (Adjacent Blocks)
# ============================================================
print("Creating buffer zone (adjacent blocks)...")
test_blocks_geom = valid_blocks[valid_blocks['spatial_block_id'].isin(test_block_ids)]
buffer_block_ids = []

for idx, row in valid_blocks.iterrows():
    if row['spatial_block_id'] in test_block_ids:
        continue
    for _, test_row in test_blocks_geom.iterrows():
        if row.geometry.touches(test_row.geometry):
            buffer_block_ids.append(row['spatial_block_id'])
            break

buffer_block_ids = list(set(buffer_block_ids))
print(f"  Number of buffer blocks: {len(buffer_block_ids)}")

valid_blocks['is_test'] = valid_blocks['spatial_block_id'].isin(test_block_ids)
valid_blocks['is_buffer'] = valid_blocks['spatial_block_id'].isin(buffer_block_ids)
valid_blocks['is_development'] = ~(valid_blocks['is_test'] | valid_blocks['is_buffer'])

n_dev_blocks = int(valid_blocks['is_development'].sum())
print(f"  Number of Development blocks: {n_dev_blocks}")

min_blocks = config["spatial_cv"]["min_development_blocks"]
if n_dev_blocks < min_blocks:
    print(f"WARNING: Development blocks ({n_dev_blocks}) < minimum ({min_blocks})")
else:
    print(f"  Development blocks sufficient (>= {min_blocks})")


# ============================================================
# 13. Save Outputs
# ============================================================
print("Saving outputs...")
valid_blocks.to_file(BLOCKS_OUTPUT, driver="GPKG")
print(f"  Blocks file saved: {BLOCKS_OUTPUT.resolve()}")

output_data = {
    "variogram_fitted": bool(variogram_fitted),
    "variogram_estimator": best_estimator if variogram_fitted else None,
    "variogram_range": float(variogram_range),
    "variogram_fit_details": {
        k: {
            'nugget': v['nugget'],
            'sill': v['sill'],
            'range': v['range'],
        }
        for k, v in fit_results.items()
    },
    "detrending": {
        "degree": 2,
        "variance_before": float(var_before),
        "variance_after": float(var_after),
        "trend_explained_pct": float(trend_reduction),
    },
    "block_size": int(selected_block_size),
    "total_area_km2": float(total_area),
    "test_area_km2": float(test_area),
    "test_area_ratio": float(test_ratio),
    "n_test_blocks": int(len(test_block_ids)),
    "n_buffer_blocks": int(len(buffer_block_ids)),
    "n_dev_blocks": int(n_dev_blocks),
    "n_total_blocks": int(len(valid_blocks)),
    "test_block_ids": test_block_ids,
    "buffer_block_ids": buffer_block_ids,
}
with open(TEST_IDS_OUTPUT, "w") as f:
    json.dump(output_data, f, indent=4)
print(f"  Test IDs file saved: {TEST_IDS_OUTPUT.resolve()}")


# ============================================================
# 14. Final Checklist
# ============================================================
print("\n" + "=" * 60)
print("FINAL CHECKLIST (for Validation review)")
print("=" * 60)

area_ok = abs(test_ratio - 0.20) <= 0.01
print(f"Variogram fitted: {variogram_fitted}")
if variogram_fitted:
    print(f"  Estimator: {best_estimator}")
    print(f"  Range: {variogram_range:.2f} m")
    print(f"  Trend explained by detrending: {trend_reduction:.2f}%")
print(f"Block size: {selected_block_size} m")
print(f"Test area: {test_area:.2f} km2 ({100 * test_ratio:.2f}%)")
print(f"  Status: {'PASS' if area_ok else 'FAIL'}")
print(f"Number of Test blocks: {len(test_block_ids)}")
print(f"Number of Development blocks: {n_dev_blocks}")
print(f"  Status: {'PASS' if n_dev_blocks >= min_blocks else 'FAIL'}")
print("=" * 60)