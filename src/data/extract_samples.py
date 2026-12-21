"""
T07 — Sample Extraction with 31 features.

Schema: 37 columns
- 6 columns from T05: pixel_id, class_id, class_name, x, y, worldcover_value
- 31 columns from T06 (Groups 1-9)

Reference: T02 v1.1, T03 v1.2, T05, T06, T07

Usage:
    python -m src.data.extract_samples
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from tqdm import tqdm

from src.utils.config import load_config


# ============================================================
# Configuration
# ============================================================
ROOT = Path(__file__).resolve().parents[2]
INPUT_PIXELS = ROOT / "data" / "interim" / "valid_reference_pixels.csv"
FEATURES_DIR = ROOT / "data" / "interim" / "features"
OUTPUT = ROOT / "data" / "processed" / "class_table_31feat.csv"
LOG_FILE = ROOT / "data" / "processed" / "extraction_log_31feat.txt"

# 31 features from T06 (organized in 9 groups)
FEATURES = [
    # G1 — Base Bands
    "B2", "B3", "B4", "B8", "B11", "B12",
    # G2 — Base Indices
    "NDVI", "NDWI", "NDBI",
    # G3 — Water Mask
    "Water_Mask",
    # G4 — Specialized Indices
    "BAEI", "DBSI", "BSI", "MNDBaI", "NDBI_NDVI_ratio",
    # G5 — Topographic
    "DEM_elevation",
    # G6 — Red Edge
    "B5", "B6", "B7", "B8A",
    # G7 — Advanced Veg
    "EVI", "MSAVI", "NDRE", "GNDVI",
    # G8 — Water/Urban
    "MNDWI", "AWEI", "IBI", "UI_urban",
    # G9 — Texture
    "NDVI_std", "B11_std", "B8A_std",
]

CHUNK_SIZE = 100_000
TARGET_CRS = "EPSG:32639"
SOURCE_CRS = "EPSG:4326"


# ============================================================
# Main
# ============================================================
def main() -> None:
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    import random
    random.seed(seed)
    np.random.seed(seed)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=" * 70)
    log("T07 v2.0 — SAMPLE EXTRACTION (31 FEATURES → 37 COLUMNS)")
    log("=" * 70)
    log(f"Input:  {INPUT_PIXELS}")
    log(f"Output: {OUTPUT}")
    log(f"Chunk:  {CHUNK_SIZE:,}")
    log(f"Seed:   {seed}")
    log("")

    # ============================================================
    # 1. Load input
    # ============================================================
    log("[1/5] Loading input pixels...")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default=None,
        help="CSV with the sample pixels (default: data/interim/valid_reference_pixels.csv). "
             "An older class table can be passed here to re-extract corrected features "
             "at exactly the same pixels; only the base columns are used.")
    args = parser.parse_args()
    input_path = Path(args.input) if args.input else INPUT_PIXELS
    log(f"      Source: {input_path}")
    base_cols = ["pixel_id", "class_id", "class_name", "x", "y", "worldcover_value"]
    header = pd.read_csv(input_path, nrows=0).columns.tolist()
    use = [c for c in base_cols if c in header]
    pixels = pd.read_csv(input_path, usecols=use)
    log(f"      Total: {len(pixels):,} rows")
    log(f"      Columns: {pixels.columns.tolist()}")

    # ============================================================
    # 2. Reproject
    # ============================================================
    log("")
    log("[2/5] Reprojecting coordinates...")

    if pixels["x"].abs().max() < 180:
        log("      Detected EPSG:4326 → reprojecting to EPSG:32639")
        transformer = Transformer.from_crs(SOURCE_CRS, TARGET_CRS, always_xy=True)
        x_utm, y_utm = transformer.transform(pixels["x"].values, pixels["y"].values)
        pixels["x"] = x_utm
        pixels["y"] = y_utm
        log(f"      ✅ x: [{x_utm.min():.0f}, {x_utm.max():.0f}]")
        log(f"      ✅ y: [{y_utm.min():.0f}, {y_utm.max():.0f}]")
    else:
        log("      Already in projected CRS")

    # ============================================================
    # 3. Open rasters
    # ============================================================
    log("")
    log("[3/5] Opening 31 Feature Stack rasters...")
    rasters = {}
    for name in FEATURES:
        path = FEATURES_DIR / f"{name}.tif"
        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")
        rasters[name] = rasterio.open(path)
    log(f"      ✅ {len(rasters)} rasters opened")

    # ============================================================
    # 4. Extract in chunks
    # ============================================================
    log("")
    log(f"[4/5] Extracting in chunks of {CHUNK_SIZE:,}...")

    chunks = []
    n_chunks = (len(pixels) + CHUNK_SIZE - 1) // CHUNK_SIZE

    for i in tqdm(range(n_chunks), desc="Extracting"):
        start = i * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, len(pixels))
        chunk = pixels.iloc[start:end].copy()

        coords = list(zip(chunk["x"], chunk["y"]))

        for name, src in rasters.items():
            values = np.array([v[0] for v in src.sample(coords)])

            if src.nodata is not None:
                values = values.astype(np.float64)
                values[values == src.nodata] = np.nan
            else:
                values = values.astype(np.float64)

            chunk[name] = values

        chunks.append(chunk)

    # ============================================================
    # 5. Build final dataset
    # ============================================================
    log("")
    log("[5/5] Building final dataset...")

    final = pd.concat(chunks, ignore_index=True)

    # T07 v2.0 schema — 37 columns
    column_order = [
        "pixel_id", "class_id", "class_name", "x", "y", "worldcover_value",
        # G1
        "B2", "B3", "B4", "B8", "B11", "B12",
        # G2
        "NDVI", "NDWI", "NDBI",
        # G3
        "Water_Mask",
        # G4
        "BAEI", "DBSI", "BSI", "MNDBaI", "NDBI_NDVI_ratio",
        # G5
        "DEM_elevation",
        # G6
        "B5", "B6", "B7", "B8A",
        # G7
        "EVI", "MSAVI", "NDRE", "GNDVI",
        # G8
        "MNDWI", "AWEI", "IBI", "UI_urban",
        # G9
        "NDVI_std", "B11_std", "B8A_std",
    ]
    final = final[column_order]

    final.to_csv(OUTPUT, index=False, encoding="utf-8")

    # ============================================================
    # Summary
    # ============================================================
    log("")
    log("=" * 70)
    log("📊 EXTRACTION SUMMARY")
    log("=" * 70)
    log(f"  Total rows:      {len(final):,}")
    log(f"  Total columns:   {len(final.columns)}")
    log(f"  File size:       {OUTPUT.stat().st_size / (1024**2):.1f} MB")
    log("")
    log("  NaN per feature (first 10):")
    for name in FEATURES[:10]:
        nan_count = int(final[name].isna().sum())
        log(f"    {name:<20s}: {nan_count:>8,}")
    log("")
    log("  Class distribution:")
    for cls, count in final["class_name"].value_counts().items():
        pct = 100 * count / len(final)
        log(f"    {cls:<12s}: {count:>10,} ({pct:.2f}%)")

    for src in rasters.values():
        src.close()

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    log("")
    log("=" * 70)
    log("✅ EXTRACTION COMPLETE — 37 columns")
    log("=" * 70)
    log(f"📄 Log saved: {LOG_FILE}")


if __name__ == "__main__":
    main()
