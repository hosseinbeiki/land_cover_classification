"""
Build the 31-feature Feature Stack for the Tehran Land-Cover project.

Features (organized in 9 groups):
- G1: Base Bands (6): B2, B3, B4, B8, B11, B12
- G2: Base Indices (3): NDVI, NDWI, NDBI
- G3: Water Mask (1): Water_Mask
- G4: Specialized Indices (5): BAEI, DBSI, BSI, MNDBaI, NDBI_NDVI_ratio
- G5: Topographic (1): DEM_elevation
- G6: Red Edge (4): B5, B6, B7, B8A
- G7: Advanced Veg (4): EVI, MSAVI, NDRE, GNDVI
- G8: Water/Urban (4): MNDWI, AWEI, IBI, UI_urban
- G9: Texture (3): NDVI_std, B11_std, B8A_std

Reference: T02 v1.1, T03 v1.2, T06

Usage:
    python -m src.data.build_feature_stack
"""

import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.transform import from_origin
from scipy.ndimage import uniform_filter
import geopandas as gpd

from src.utils.config import load_config


# ============================================================
# Configuration
# ============================================================
ROOT = Path(__file__).resolve().parents[2]

SAFE_DIR = ROOT / "data" / "raw" / "sentinel2" / (
    "S2A_MSIL2A_20250702T072321_N0511_R006_T39SWV_20250702T104818.SAFE"
)
GRANULE = "L2A_T39SWV_A052370_20250702T072413"
STUDY_AREA = ROOT / "data" / "raw" / "study_area" / "tehran_boundary.gpkg"
DEM_PATH = ROOT / "data" / "raw" / "dem" / "Copernicus_DSM_10_N35_00_E051_00_DEM.tif"
OUTPUT_DIR = ROOT / "data" / "interim" / "features"
LOG_FILE = OUTPUT_DIR / "preprocessing_log.txt"

# Reference grid settings
TARGET_CRS = "EPSG:32639"
TARGET_RES = 10.0
BUFFER_M = 100
NODATA = -9999.0
LZW_PROFILE_OPTS = {"compress": "lzw"}

# SCL masking
MASKED_SCL_CLASSES = {1, 2, 3, 8, 9, 10, 11}

# Water Mask thresholds
WATER_B11_THRESHOLD = 1500.0   # was 2500 on offset-inflated DN; = 2500 - 1000 on corrected DN (same physical boundary)
WATER_B2_THRESHOLD = 800.0     # was 1800 on offset-inflated DN; = 1800 - 1000 on corrected DN

# Texture window size
TEXTURE_WINDOW = 5

# Sentinel-2 reflectance scale factor
REFLECTANCE_SCALE = 10000.0

# Radiometric offset (BOA_ADD_OFFSET). For L2A products with processing
# baseline >= 04.00 (acquired after 2022-01-25, e.g. this N0511 scene) the
# stored DN = reflectance * 10000 + 1000, so 1000 MUST be subtracted before
# any index is computed. The value is read from the product metadata when
# possible; this is the fallback.
DEFAULT_BOA_ADD_OFFSET = -1000.0
MIN_VALID_DN = 1.0   # DN after offset is clipped here (reflectance 0.0001)


def get_boa_offset(safe_dir) -> float:
    """Read BOA_ADD_OFFSET from MTD_MSIL2A.xml; fall back to the baseline rule."""
    mtd = Path(safe_dir) / "MTD_MSIL2A.xml"
    if mtd.exists():
        m = re.search(r"<BOA_ADD_OFFSET[^>]*>\s*(-?\d+(?:\.\d+)?)\s*</BOA_ADD_OFFSET>",
                      mtd.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return float(m.group(1))
    base = re.search(r"_N(\d{4})_", Path(safe_dir).name)
    if base and int(base.group(1)) >= 400:
        return DEFAULT_BOA_ADD_OFFSET
    return 0.0


def apply_boa_offset(arr, offset: float):
    """DN -> (DN + offset), clipped at MIN_VALID_DN; NaN stays NaN."""
    arr = np.asarray(arr, dtype=np.float32)
    if offset == 0.0:
        return arr
    out = arr + np.float32(offset)
    return np.where(np.isnan(arr), np.nan, np.maximum(out, MIN_VALID_DN)).astype(np.float32)

# Band groups
BANDS_10M = ["B02", "B03", "B04", "B08"]
BANDS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]


# ============================================================
# Reference grid
# ============================================================
def compute_reference_grid() -> dict:
    gdf = gpd.read_file(STUDY_AREA)
    if gdf.crs.to_epsg() != 32639:
        gdf = gdf.to_crs(epsg=32639)

    minx, miny, maxx, maxy = gdf.total_bounds
    minx -= BUFFER_M
    miny -= BUFFER_M
    maxx += BUFFER_M
    maxy += BUFFER_M

    minx = np.floor(minx / TARGET_RES) * TARGET_RES
    miny = np.floor(miny / TARGET_RES) * TARGET_RES
    maxx = np.ceil(maxx / TARGET_RES) * TARGET_RES
    maxy = np.ceil(maxy / TARGET_RES) * TARGET_RES

    width = int(round((maxx - minx) / TARGET_RES))
    height = int(round((maxy - miny) / TARGET_RES))

    transform = from_origin(minx, maxy, TARGET_RES, TARGET_RES)

    return {
        "transform": transform,
        "width": width,
        "height": height,
        "bounds": (minx, miny, maxx, maxy),
    }


# ============================================================
# Read & reproject
# ============================================================
def read_and_reproject(source_path, ref, resampling):
    dest = np.full((ref["height"], ref["width"]), np.nan, dtype=np.float32)

    with rasterio.open(source_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dest,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref["transform"],
            dst_crs=TARGET_CRS,
            resampling=resampling,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
    return dest


def find_band(folder, band_id):
    matches = list(folder.glob(f"*_{band_id}_*.jp2"))
    if not matches:
        raise FileNotFoundError(f"Band {band_id} not found in {folder}")
    return matches[0]


# ============================================================
# Texture helper
# ============================================================
def local_std(arr, size=TEXTURE_WINDOW):
    """
    Local standard deviation via uniform filter (NaN-aware).

    NaN / nodata pixels are excluded from the window statistics instead of
    being replaced by 0 (which would bias the std near study-area edges and
    masked pixels). Computed in float64 to avoid the cancellation error of
    E[x^2] - E[x]^2. Pixels that are NaN in the input stay NaN.
    """
    arr = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0)
    w = uniform_filter(valid.astype(np.float64), size=size)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = uniform_filter(filled, size=size) / w
        sq_mean = uniform_filter(filled ** 2, size=size) / w
        var = np.maximum(sq_mean - mean ** 2, 0.0)
        out = np.sqrt(var)
    out[~valid | (w <= 0)] = np.nan
    return out.astype(np.float32)


# ============================================================
# Save raster
# ============================================================
def save_raster(path, data, ref, dtype="float32"):
    if dtype == "float32":
        out = np.where(np.isnan(data), NODATA, data).astype(np.float32)
        nodata_val = NODATA
    elif dtype == "uint8":
        out = np.nan_to_num(data, nan=255).astype(np.uint8)
        nodata_val = 255
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    profile = {
        "driver": "GTiff",
        "dtype": dtype,
        "nodata": nodata_val,
        "width": ref["width"],
        "height": ref["height"],
        "count": 1,
        "crs": TARGET_CRS,
        "transform": ref["transform"],
        **LZW_PROFILE_OPTS,
    }

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)


# ============================================================
# Main
# ============================================================
def main() -> None:
    # Load config and set seed (T04 compliance)
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    import random
    random.seed(seed)
    np.random.seed(seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=" * 70)
    log("T06 — BUILD 31-FEATURE STACK (v2.2)")
    log("=" * 70)
    log(f"SAFE:        {SAFE_DIR.name}")
    log(f"Granule:     {GRANULE}")
    log(f"Study Area:  {STUDY_AREA.name}")
    log(f"Output:      {OUTPUT_DIR}")
    log(f"Seed:        {seed}")
    log("")

    # ============================================================
    # 1. Reference grid
    # ============================================================
    log("[1/8] Computing reference grid...")
    ref = compute_reference_grid()
    log(f"      CRS:    {TARGET_CRS}")
    log(f"      Res:    {TARGET_RES}m")
    log(f"      Shape:  {ref['height']} × {ref['width']}")
    log(f"      Bounds: {ref['bounds']}")
    log("")

    # ============================================================
    # 2. Locate bands
    # ============================================================
    log("[2/8] Locating granule bands...")
    granule_dir = SAFE_DIR / "GRANULE" / GRANULE / "IMG_DATA"
    r10 = granule_dir / "R10m"
    r20 = granule_dir / "R20m"
    log("")

    # ============================================================
    # 3. Load all bands
    # ============================================================
    log("[3/8] Loading & reprojecting bands...")
    bands = {}

    # 10m native
    for bid in BANDS_10M:
        path = find_band(r10, bid)
        name = bid.replace("B0", "B") if bid.startswith("B0") else bid
        bands[name] = read_and_reproject(path, ref, Resampling.bilinear)
        log(f"      ✅ {name} (10m native)")

    # 20m → 10m
    for bid in BANDS_20M:
        path = find_band(r20, bid)
        name = bid.replace("B05", "B5").replace("B06", "B6") \
                  .replace("B07", "B7").replace("B8A", "B8A") \
                  .replace("B11", "B11").replace("B12", "B12")
        bands[name] = read_and_reproject(path, ref, Resampling.bilinear)
        log(f"      ✅ {name} (20m → 10m bilinear)")

    # Radiometric correction: remove the L2A BOA offset from all spectral bands
    boa_offset = get_boa_offset(SAFE_DIR)
    log(f"      BOA_ADD_OFFSET = {boa_offset:+.0f}")
    for name in list(bands):
        n_neg = int(np.nansum(bands[name] + boa_offset < MIN_VALID_DN))
        bands[name] = apply_boa_offset(bands[name], boa_offset)
        if n_neg:
            log(f"      {name}: {n_neg:,} pixels clipped to DN {MIN_VALID_DN:.0f} after offset")

    # SCL
    scl_path = find_band(r20, "SCL")
    scl = read_and_reproject(scl_path, ref, Resampling.nearest)
    log(f"      ✅ SCL (20m → 10m nearest)")
    log("")

    # ============================================================
    # 4. DEM
    # ============================================================
    log("[4/8] Loading DEM...")
    bands["DEM_elevation"] = read_and_reproject(DEM_PATH, ref, Resampling.bilinear)
    log(f"      ✅ DEM_elevation (30m → 10m bilinear)")
    log("")

    # ============================================================
    # 5. SCL Masking
    # ============================================================
    log("[5/8] Applying SCL masking...")
    mask = np.isin(scl, list(MASKED_SCL_CLASSES))
    mask |= np.isnan(scl)

    masked_count = int(mask.sum())
    total_count = mask.size
    log(f"      Masked pixels: {masked_count:,} "
        f"({100 * masked_count / total_count:.2f}%)")

    for name in bands:
        bands[name] = bands[name].copy()
        bands[name][mask] = np.nan
    log("")

    # ============================================================
    # 6. Compute indices
    # ============================================================
    log("[6/8] Computing indices...")

    b2 = bands["B2"]
    b3 = bands["B3"]
    b4 = bands["B4"]
    b5 = bands["B5"]
    b6 = bands["B6"]
    b7 = bands["B7"]
    b8a = bands["B8A"]
    b8 = bands["B8"]
    b11 = bands["B11"]
    b12 = bands["B12"]

    # Normalized versions (0-1)
    b2_n = b2 / REFLECTANCE_SCALE
    b3_n = b3 / REFLECTANCE_SCALE
    b4_n = b4 / REFLECTANCE_SCALE
    b8_n = b8 / REFLECTANCE_SCALE
    b11_n = b11 / REFLECTANCE_SCALE
    b12_n = b12 / REFLECTANCE_SCALE

    with np.errstate(divide="ignore", invalid="ignore"):
        # --------------------------------------------------------
        # G2 — Base indices
        # --------------------------------------------------------
        ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
        ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
        ndbi = (b11 - b8) / (b11 + b8 + 1e-6)

        # --------------------------------------------------------
        # G3 — Water mask
        # --------------------------------------------------------
        water_mask = (
            (ndwi > 0.0) &
            (b11 < WATER_B11_THRESHOLD) &
            (b2 < WATER_B2_THRESHOLD)
        ).astype(np.float32)

        # --------------------------------------------------------
        # G4 — Specialized indices
        # --------------------------------------------------------
        baei = (b4 + 0.3 * REFLECTANCE_SCALE) / (b3 + b11 + 1e-6)
        dbsi = ((b11 - b3) / (b11 + b3 + 1e-6)) - ndvi
        bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + 1e-6)
        mndbai = (b4 - b2) / (b4 + b2 + 1e-6)
        ndbi_ndvi_ratio = ndbi / (ndvi + 1.0)

        # --------------------------------------------------------
        # G7 — Advanced vegetation indices
        # --------------------------------------------------------
        # EVI (with safety denominator + output clip)
        evi_num = 2.5 * (b8_n - b4_n)
        evi_den = b8_n + 6.0 * b4_n - 7.5 * b2_n + 1.0
        evi_den = np.where(
            np.abs(evi_den) < 0.1,
            np.sign(evi_den + 1e-6) * 0.1,
            evi_den,
        )
        evi = evi_num / evi_den
        evi = np.clip(evi, -1.0, 1.0)

        # MSAVI
        msavi = (2.0 * b8_n + 1.0 - np.sqrt(
            np.maximum((2.0 * b8_n + 1.0) ** 2 - 8.0 * (b8_n - b4_n), 0.0)
        )) / 2.0

        # NDRE
        ndre = (b8 - b5) / (b8 + b5 + 1e-6)

        # GNDVI
        gndvi = (b8 - b3) / (b8 + b3 + 1e-6)

        # --------------------------------------------------------
        # G8 — Water/Urban indices
        # --------------------------------------------------------
        # MNDWI
        mndwi = (b3 - b11) / (b3 + b11 + 1e-6)

        # AWEI
        awei = 4.0 * (b3_n - b11_n) - (0.25 * b8_n + 2.75 * b12_n)

        # IBI (with safety denominator + clip to [-1, 1])
        savi_n = ((b8_n - b4_n) / (b8_n + b4_n + 0.5)) * 1.5
        mndwi_n = (b3_n - b11_n) / (b3_n + b11_n + 1e-6)
        ndbi_n = (b11_n - b8_n) / (b11_n + b8_n + 1e-6)

        denom = ndbi_n + (savi_n + mndwi_n) / 2.0
        denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        ibi = (ndbi_n - (savi_n + mndwi_n) / 2.0) / denom
        ibi = np.clip(ibi, -1.0, 1.0)

        # UI (Urban Index)
        ui_urban = (b11 - b8) / (b11 + b8 + 1e-6)

    # --------------------------------------------------------
    # Clean inf/nan
    # --------------------------------------------------------
    def clean(arr):
        arr = np.asarray(arr, dtype=np.float32)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        return arr

    ndvi = clean(ndvi)
    ndwi = clean(ndwi)
    ndbi = clean(ndbi)
    baei = clean(baei)
    dbsi = clean(dbsi)
    bsi = clean(bsi)
    mndbai = clean(mndbai)
    ndbi_ndvi_ratio = clean(ndbi_ndvi_ratio)
    evi = clean(evi)
    msavi = clean(msavi)
    ndre = clean(ndre)
    gndvi = clean(gndvi)
    mndwi = clean(mndwi)
    awei = clean(awei)
    ibi = clean(ibi)
    ui_urban = clean(ui_urban)

    # Re-apply SCL mask
    for arr in [ndvi, ndwi, ndbi, baei, dbsi, bsi, mndbai,
                ndbi_ndvi_ratio, evi, msavi, ndre, gndvi,
                mndwi, awei, ibi, ui_urban]:
        arr[mask] = np.nan

    log("      ✅ G2 — Base indices: NDVI, NDWI, NDBI")
    log("      ✅ G3 — Water Mask")
    log("      ✅ G4 — Specialized: BAEI, DBSI, BSI, MNDBaI, NDBI_NDVI_ratio")
    log("      ✅ G7 — Advanced Veg: EVI, MSAVI, NDRE, GNDVI")
    log("      ✅ G8 — Water/Urban: MNDWI, AWEI, IBI, UI_urban")
    log("")

    # ============================================================
    # 7. Texture features
    # ============================================================
    log("[7/8] Computing texture features...")
    ndvi_std = local_std(ndvi, TEXTURE_WINDOW)
    b11_std = local_std(b11, TEXTURE_WINDOW)
    b8a_std = local_std(b8a, TEXTURE_WINDOW)

    ndvi_std[mask] = np.nan
    b11_std[mask] = np.nan
    b8a_std[mask] = np.nan

    log(f"      ✅ G9 — Texture ({TEXTURE_WINDOW}×{TEXTURE_WINDOW}): "
        f"NDVI_std, B11_std, B8A_std")
    log("")

    # ============================================================
    # 8. Save all 31 rasters
    # ============================================================
    log("[8/8] Saving 31 rasters...")

    # G1 — Base Bands
    save_raster(OUTPUT_DIR / "B2.tif", bands["B2"], ref)
    save_raster(OUTPUT_DIR / "B3.tif", bands["B3"], ref)
    save_raster(OUTPUT_DIR / "B4.tif", bands["B4"], ref)
    save_raster(OUTPUT_DIR / "B8.tif", bands["B8"], ref)
    save_raster(OUTPUT_DIR / "B11.tif", bands["B11"], ref)
    save_raster(OUTPUT_DIR / "B12.tif", bands["B12"], ref)

    # G2 — Base Indices
    save_raster(OUTPUT_DIR / "NDVI.tif", ndvi, ref)
    save_raster(OUTPUT_DIR / "NDWI.tif", ndwi, ref)
    save_raster(OUTPUT_DIR / "NDBI.tif", ndbi, ref)

    # G3 — Water Mask (uint8)
    wm_clean = np.where(mask, 255, water_mask).astype(np.uint8)
    save_raster(OUTPUT_DIR / "Water_Mask.tif", wm_clean, ref, dtype="uint8")

    # G4 — Specialized Indices
    save_raster(OUTPUT_DIR / "BAEI.tif", baei, ref)
    save_raster(OUTPUT_DIR / "DBSI.tif", dbsi, ref)
    save_raster(OUTPUT_DIR / "BSI.tif", bsi, ref)
    save_raster(OUTPUT_DIR / "MNDBaI.tif", mndbai, ref)
    save_raster(OUTPUT_DIR / "NDBI_NDVI_ratio.tif", ndbi_ndvi_ratio, ref)

    # G5 — Topographic
    save_raster(OUTPUT_DIR / "DEM_elevation.tif", bands["DEM_elevation"], ref)

    # G6 — Red Edge Bands
    save_raster(OUTPUT_DIR / "B5.tif", bands["B5"], ref)
    save_raster(OUTPUT_DIR / "B6.tif", bands["B6"], ref)
    save_raster(OUTPUT_DIR / "B7.tif", bands["B7"], ref)
    save_raster(OUTPUT_DIR / "B8A.tif", bands["B8A"], ref)

    # G7 — Advanced Vegetation Indices
    save_raster(OUTPUT_DIR / "EVI.tif", evi, ref)
    save_raster(OUTPUT_DIR / "MSAVI.tif", msavi, ref)
    save_raster(OUTPUT_DIR / "NDRE.tif", ndre, ref)
    save_raster(OUTPUT_DIR / "GNDVI.tif", gndvi, ref)

    # G8 — Water/Urban Indices
    save_raster(OUTPUT_DIR / "MNDWI.tif", mndwi, ref)
    save_raster(OUTPUT_DIR / "AWEI.tif", awei, ref)
    save_raster(OUTPUT_DIR / "IBI.tif", ibi, ref)
    save_raster(OUTPUT_DIR / "UI_urban.tif", ui_urban, ref)

    # G9 — Texture
    save_raster(OUTPUT_DIR / "NDVI_std.tif", ndvi_std, ref)
    save_raster(OUTPUT_DIR / "B11_std.tif", b11_std, ref)
    save_raster(OUTPUT_DIR / "B8A_std.tif", b8a_std, ref)

    log("      ✅ All 31 rasters saved")
    log("")

    # ============================================================
    # Summary statistics
    # ============================================================
    log("=" * 70)
    log("📊 FEATURE STATISTICS")
    log("=" * 70)

    features_summary = {
        "B2": bands["B2"],
        "B3": bands["B3"],
        "B4": bands["B4"],
        "B8": bands["B8"],
        "B11": bands["B11"],
        "B12": bands["B12"],
        "NDVI": ndvi,
        "NDWI": ndwi,
        "NDBI": ndbi,
        "Water_Mask": water_mask,
        "BAEI": baei,
        "DBSI": dbsi,
        "BSI": bsi,
        "MNDBaI": mndbai,
        "NDBI_NDVI_ratio": ndbi_ndvi_ratio,
        "DEM_elevation": bands["DEM_elevation"],
        "B5": bands["B5"],
        "B6": bands["B6"],
        "B7": bands["B7"],
        "B8A": bands["B8A"],
        "EVI": evi,
        "MSAVI": msavi,
        "NDRE": ndre,
        "GNDVI": gndvi,
        "MNDWI": mndwi,
        "AWEI": awei,
        "IBI": ibi,
        "UI_urban": ui_urban,
        "NDVI_std": ndvi_std,
        "B11_std": b11_std,
        "B8A_std": b8a_std,
    }

    log(f"{'Feature':<20s} {'Min':>15s} {'Max':>15s} {'Mean':>15s}")
    log("-" * 70)
    for name, arr in features_summary.items():
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            log(f"{name:<20s} {'NaN':>15s} {'NaN':>15s} {'NaN':>15s}")
            continue
        log(f"{name:<20s} {valid.min():>15.4f} {valid.max():>15.4f} "
            f"{valid.mean():>15.4f}")

    log("")
    log("=" * 70)
    log("✅ BUILD COMPLETE — 31 FEATURES")
    log("=" * 70)

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print()
    print(f"📄 Log saved: {LOG_FILE}")


if __name__ == "__main__":
    main()
