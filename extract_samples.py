"""
Extract 9-feature samples at given point locations.

Reads a point file (GeoPackage/Shapefile/CSV) and samples the 9 baseline
rasters (B2, B3, B4, B8, B11, B12, NDVI, NDWI, NDBI) at each point.

Output: data/processed/class_table.csv

Usage:
    python src/data/extract_samples.py --points data/processed/points.gpkg
    python src/data/extract_samples.py --points points.gpkg --output out.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from tqdm import tqdm

from src.utils.config import load_config, get_path


# ============================================================
# Constants
# ============================================================
FEATURE_NAMES = ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDWI", "NDBI"]
NODATA_VALUE = -9999.0
CHUNK_SIZE = 100_000


# ============================================================
# Point loading
# ============================================================
def load_points(path: Path) -> np.ndarray:
    """Load point coordinates as (N, 2) array in raster CRS."""
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if "x" not in df.columns or "y" not in df.columns:
            raise ValueError("CSV must have 'x' and 'y' columns.")
        return df[["x", "y"]].to_numpy()

    gdf = gpd.read_file(path)
    return np.column_stack([gdf.geometry.x, gdf.geometry.y])


# ============================================================
# Sampling (using rasterio.sample)
# ============================================================
def sample_all_features(points: np.ndarray, features_dir: Path) -> pd.DataFrame:
    """
    Sample all 9 features at the given points using rasterio.sample(),
    chunk by chunk.
    """
    n_points = len(points)
    results = {name: np.full(n_points, np.nan, dtype=np.float32)
               for name in FEATURE_NAMES}

    # Open all rasters
    srcs = {name: rasterio.open(features_dir / f"{name}.tif")
            for name in FEATURE_NAMES}

    # Validate grids are aligned
    ref_shape = srcs["B2"].shape
    ref_transform = srcs["B2"].transform
    for name, src in srcs.items():
        if src.shape != ref_shape:
            raise ValueError(f"Shape mismatch for {name}")
        if src.transform != ref_transform:
            raise ValueError(f"Transform mismatch for {name}")

    # Chunk-based extraction
    n_chunks = int(np.ceil(n_points / CHUNK_SIZE))
    for chunk_idx in tqdm(range(n_chunks), desc="Extracting samples"):
        start = chunk_idx * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, n_points)
        chunk = points[start:end]

        # rasterio.sample() expects an iterable of (x, y) pairs
        for name, src in srcs.items():
            sampled = src.sample(chunk)               # generator of arrays
            vals = np.array([v[0] for v in sampled], dtype=np.float32)
            results[name][start:end] = vals

    # Close rasters
    for src in srcs.values():
        src.close()

    # Build DataFrame
    df = pd.DataFrame({
        "x": points[:, 0],
        "y": points[:, 1],
        **{name: results[name] for name in FEATURE_NAMES},
    })

    # Convert NODATA (-9999) → NaN
    for name in FEATURE_NAMES:
        df.loc[df[name] == NODATA_VALUE, name] = np.nan

    return df


# ============================================================
# Main
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 9-feature samples at given points."
    )
    parser.add_argument(
        "--points", type=str, required=True,
        help="Path to input point file (.gpkg, .shp, .geojson, or .csv)."
    )
    parser.add_argument(
        "--output", type=str, default="data/processed/class_table.csv",
        help="Path to output CSV (default: data/processed/class_table.csv)."
    )
    args = parser.parse_args()

    points_path = Path(args.points)
    output_path = Path(args.output)

    # Load config
    cfg = load_config()
    features_dir = Path(get_path(cfg, "data_interim")) / "features"

    print(f"Points:   {points_path}")
    print(f"Features: {features_dir}")
    print(f"Output:   {output_path}")
    print()

    # Load points
    points = load_points(points_path)
    print(f"✅ Loaded {len(points):,} points")

    # Sample
    df = sample_all_features(points, features_dir)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Saved: {output_path}")
    print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"   NaN count per feature:")
    for name in FEATURE_NAMES:
        n_nan = df[name].isna().sum()
        pct = 100 * n_nan / len(df)
        print(f"     {name:6s}: {n_nan:,} ({pct:.2f}%)")


if __name__ == "__main__":
    main()