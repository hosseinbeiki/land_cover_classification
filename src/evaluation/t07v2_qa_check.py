"""
T07v2 — QA Verification for the 29-feature cleaned dataset.

Verifies `class_table_29feat_clean.csv` against the 29-feature schema
defined in T03 v1.2 and the T07 acceptance criteria.

Reference: T02 v1.1, T03 v1.2, T05, T06, T07

Usage:
    python -m src.evaluation.t07v2_qa_check
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.utils.config import load_config, get_feature_names


# ============================================================
# Configuration
# ============================================================
CHUNK_SIZE = 500_000

BASE_COLS = [
    "pixel_id", "class_id", "class_name",
    "x", "y", "worldcover_value",
]

# Features with expected [-1, 1] range
NORMALIZED_INDICES = {
    "NDVI", "NDWI", "NDBI", "MNDWI",
    "BSI", "DBSI", "MNDBaI", "NDBI_NDVI_ratio",
    "EVI", "MSAVI", "NDRE", "IBI", "BAEI",
}

# UTM Zone 39N expected bounds (from T06 reference grid)
EXPECTED_X_MIN, EXPECTED_X_MAX = 500_000, 560_000
EXPECTED_Y_MIN, EXPECTED_Y_MAX = 3_930_000, 3_970_000

EXPECTED_CLASSES = {"water", "vegetation", "built_up", "bare_land"}


# ============================================================
# Helper: pretty print
# ============================================================
def h1(title: str) -> None:
    print()
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)


def h2(title: str) -> None:
    print()
    print(f"--- {title} " + "-" * (73 - len(title)))


def ok(msg: str) -> None:
    print(f"  [PASS] {msg}")


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


# ============================================================
# Main QA
# ============================================================
def main() -> int:
    cfg = load_config("configs/archive/config_baseline.yaml")
    feature_names = get_feature_names(cfg)
    path = Path(cfg["features"]["path"])

    expected_cols = BASE_COLS + feature_names
    expected_n = len(expected_cols)

    h1("T07v2 — QA VERIFICATION (29-FEATURE DATASET)")
    print(f"  File:            {path}")
    print(f"  Expected cols:   {expected_n}  (6 base + 29 features)")
    print(f"  Chunk size:      {CHUNK_SIZE:,}")

    # --------------------------------------------------------
    # A. File existence
    # --------------------------------------------------------
    h2("A. File existence")
    if not path.exists():
        fail(f"File not found: {path.resolve()}")
        return 1
    size_gb = path.stat().st_size / (1024 ** 3)
    ok(f"File exists — size: {size_gb:.2f} GB")

    # --------------------------------------------------------
    # B. Header check
    # --------------------------------------------------------
    h2("B. Header / schema")
    header = pd.read_csv(path, nrows=0)
    actual_cols = list(header.columns)
    actual_n = len(actual_cols)

    print(f"  Actual columns:  {actual_n}")
    if actual_n == expected_n:
        ok(f"Column count = {expected_n}")
    else:
        fail(f"Column count mismatch (expected {expected_n}, got {actual_n})")

    if actual_cols == expected_cols:
        ok("Column names and order match schema")
    else:
        fail("Column names or order do NOT match expected schema")
        print(f"  Expected: {expected_cols}")
        print(f"  Actual  : {actual_cols}")

    # --------------------------------------------------------
    # C. Streamed passes — accumulate statistics
    # --------------------------------------------------------
    h2("C. Streaming statistics")

    # Running totals
    total_rows = 0
    nan_counts = {c: 0 for c in feature_names}
    class_counts = {c: 0 for c in EXPECTED_CLASSES}
    unknown_classes = set()

    # Water mask confusion (water class)
    water_total = 0
    water_mask_hits = 0
    non_water_total = 0
    non_water_mask_hits = 0

    # Feature min/max
    feat_min = {c: np.inf for c in feature_names}
    feat_max = {c: -np.inf for c in feature_names}

    # Coordinate bounds
    x_min_running, x_max_running = np.inf, -np.inf
    y_min_running, y_max_running = np.inf, -np.inf

    # Duplicate detection (chunk-local + global accumulators)
    pixel_ids_seen: set = set()
    duplicate_pixel_ids = 0

    # Read in chunks
    n_chunks = 0
    reader = pd.read_csv(
        path, chunksize=CHUNK_SIZE, low_memory=False,
    )
    for chunk in reader:
        n_chunks += 1
        total_rows += len(chunk)

        # NaN counts
        for c in feature_names:
            nan_counts[c] += int(chunk[c].isna().sum())

        # Class distribution
        cls_counts = chunk["class_name"].value_counts()
        for cls, cnt in cls_counts.items():
            if cls in class_counts:
                class_counts[cls] += int(cnt)
            else:
                unknown_classes.add(cls)

        # Water_Mask vs water class
        w = chunk["class_name"] == "water"
        m = chunk["Water_Mask"] == 1
        water_total += int(w.sum())
        water_mask_hits += int((w & m).sum())
        non_water_total += int((~w).sum())
        non_water_mask_hits += int((~w & m).sum())

        # Feature ranges
        for c in feature_names:
            arr = chunk[c].to_numpy(dtype=np.float64, na_value=np.nan)
            finite = arr[np.isfinite(arr)]
            if len(finite) > 0:
                mn = float(finite.min())
                mx = float(finite.max())
                if mn < feat_min[c]:
                    feat_min[c] = mn
                if mx > feat_max[c]:
                    feat_max[c] = mx

        # Coordinate bounds
        x_vals = chunk["x"].to_numpy(dtype=np.float64)
        y_vals = chunk["y"].to_numpy(dtype=np.float64)
        x_min_running = min(x_min_running, float(x_vals.min()))
        x_max_running = max(x_max_running, float(x_vals.max()))
        y_min_running = min(y_min_running, float(y_vals.min()))
        y_max_running = max(y_max_running, float(y_vals.max()))

        # Duplicate pixel_id (global)
        chunk_ids = chunk["pixel_id"].astype(str)
        new_ids = chunk_ids[~chunk_ids.isin(pixel_ids_seen)]
        duplicate_pixel_ids += len(chunk_ids) - len(new_ids)
        pixel_ids_seen.update(new_ids.tolist())

    ok(f"Streamed {n_chunks} chunks — {total_rows:,} rows read")

    # --------------------------------------------------------
    # D. Row count
    # --------------------------------------------------------
    h2("D. Row count")
    print(f"  Total rows: {total_rows:,}")

    # --------------------------------------------------------
    # E. Missing values
    # --------------------------------------------------------
    h2("E. Missing values (NaN per feature)")
    total_nan = sum(nan_counts.values())
    if total_nan == 0:
        ok("No NaN values in any feature column")
    else:
        warn(f"Total NaN cells: {total_nan:,}")
        print(f"  {'Feature':<22s} {'NaN Count':>12s} {'%':>8s}")
        print("  " + "-" * 46)
        for c in feature_names:
            n = nan_counts[c]
            pct = 100.0 * n / total_rows if total_rows else 0.0
            flag = " <--" if n > 0 else ""
            print(f"  {c:<22s} {n:>12,} {pct:>7.3f}%{flag}")

    # --------------------------------------------------------
    # F. Duplicate pixel_id
    # --------------------------------------------------------
    h2("F. Duplicate pixel_id")
    if duplicate_pixel_ids == 0:
        ok("No duplicate pixel_id")
    else:
        fail(f"Duplicate pixel_id count: {duplicate_pixel_ids:,}")

    # --------------------------------------------------------
    # G. Class distribution
    # --------------------------------------------------------
    h2("G. Class distribution")
    print(f"  {'Class':<14s} {'Count':>12s} {'Share':>10s}")
    print("  " + "-" * 40)
    for cls in ["built_up", "vegetation", "bare_land", "water"]:
        cnt = class_counts.get(cls, 0)
        pct = 100.0 * cnt / total_rows if total_rows else 0.0
        print(f"  {cls:<14s} {cnt:>12,} {pct:>9.2f}%")

    if unknown_classes:
        fail(f"Unexpected classes found: {sorted(unknown_classes)}")
    else:
        ok("All 4 expected classes present, no unknown classes")

    missing_classes = [c for c in EXPECTED_CLASSES if class_counts.get(c, 0) == 0]
    if missing_classes:
        fail(f"Missing classes: {missing_classes}")
    else:
        ok("All 4 classes have > 0 samples")

    # --------------------------------------------------------
    # H. Water_Mask accuracy
    # --------------------------------------------------------
    h2("H. Water_Mask verification")
    print(f"  Water class total:      {water_total:,}")
    print(f"  Water_Mask==1 on water: {water_mask_hits:,}")
    print(f"  Non-water total:        {non_water_total:,}")
    print(f"  Water_Mask==1 on non-w: {non_water_mask_hits:,}")
    if water_total > 0:
        recall = 100.0 * water_mask_hits / water_total
        print(f"  Recall (water):         {recall:.2f}%")
        if recall >= 90.0:
            ok(f"Water recall >= 90% ({recall:.2f}%)")
        else:
            warn(f"Water recall below 90% ({recall:.2f}%)")
    if non_water_total > 0:
        fp_rate = 100.0 * non_water_mask_hits / non_water_total
        print(f"  False positive rate:    {fp_rate:.4f}%")
        if fp_rate < 0.01:
            ok("False positive rate < 0.01%")
        else:
            warn(f"False positive rate >= 0.01% ({fp_rate:.4f}%)")

    # --------------------------------------------------------
    # I. Coordinate bounds
    # --------------------------------------------------------
    h2("I. Coordinate bounds (EPSG:32639 expected)")
    print(f"  x: [{x_min_running:,.1f}, {x_max_running:,.1f}]")
    print(f"  y: [{y_min_running:,.1f}, {y_max_running:,.1f}]")
    if EXPECTED_X_MIN <= x_min_running and x_max_running <= EXPECTED_X_MAX:
        ok("x within expected UTM Zone 39N range")
    else:
        warn("x outside expected range")
    if EXPECTED_Y_MIN <= y_min_running and y_max_running <= EXPECTED_Y_MAX:
        ok("y within expected UTM Zone 39N range")
    else:
        warn("y outside expected range")

    # --------------------------------------------------------
    # J. Feature min/max
    # --------------------------------------------------------
    h2("J. Feature value ranges")
    print(f"  {'Feature':<22s} {'Min':>14s} {'Max':>14s}  {'Check':<10s}")
    print("  " + "-" * 62)
    for c in feature_names:
        mn = feat_min[c]
        mx = feat_max[c]
        check = ""
        if c in NORMALIZED_INDICES:
            if -1.001 <= mn and mx <= 1.001:
                check = "OK [-1,1]"
            else:
                check = "!! range"
        elif c == "Water_Mask":
            if mn >= 0 and mx <= 1:
                check = "OK {0,1}"
            else:
                check = "!! values"
        else:
            check = "OK"
        print(f"  {c:<22s} {mn:>14.4f} {mx:>14.4f}  {check:<10s}")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    h1("QA SUMMARY")
    checks = [
        ("File exists",              path.exists()),
        ("Column count = 35",        actual_n == expected_n),
        ("Column names match",       actual_cols == expected_cols),
        ("No NaN",                   total_nan == 0),
        ("No dup pixel_id",          duplicate_pixel_ids == 0),
        ("All 4 classes present",    not missing_classes),
        ("Water recall >= 90%",      water_total > 0 and 100.0 * water_mask_hits / water_total >= 90.0),
    ]
    for name, passed in checks:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status}  {name}")

    overall = all(p for _, p in checks)
    print()
    if overall:
        print("  ** OVERALL: PASS **")
        return 0
    print("  ** OVERALL: FAIL — review items above **")
    return 1


if __name__ == "__main__":
    sys.exit(main())
