"""
Check that the feature rasters used by t11_predict agree with the class table
the model was trained on.

For a random sample of table pixels, every final feature is read from its raster
at the same (x, y) and compared with the table value; the final model is also
applied to both versions and the share of identical predictions is reported.

Usage:
    python -m src.evaluation.check_raster_table_consistency
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_path, load_and_validate  # noqa: E402

CONFIG_PATH = "configs/archive/config_baseline.yaml"
N_SAMPLE = 50_000
SEED = 42
ABS_TOL = 1e-3
REL_TOL = 1e-4


def sample_raster(path, xs, ys):
    with rasterio.open(path) as src:
        rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)
        data = src.read(1)
        ok = (rows >= 0) & (rows < data.shape[0]) & (cols >= 0) & (cols < data.shape[1])
        out = np.full(len(xs), np.nan)
        out[ok] = data[rows[ok], cols[ok]]
        nodata = src.nodata
    if nodata is not None:
        out[out == nodata] = np.nan
    return out


def compare(table_values, raster_values):
    """Number of pixels whose values differ beyond the tolerance."""
    a = np.asarray(table_values, dtype=np.float64)
    b = np.asarray(raster_values, dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a - b)
    bad = both & (diff > ABS_TOL + REL_TOL * np.abs(a))
    return int(bad.sum()), int(both.sum()), float(np.nanmax(np.where(both, diff, np.nan))) \
        if both.any() else float("nan")


def main():
    config = load_and_validate(CONFIG_PATH)
    processed = get_path(config, "data_processed")
    interim = get_path(config, "data_interim") / "features"
    model_dir = get_path(config, "experiments") / "T10_Model"

    feats = json.loads((model_dir / "feature_stack_final.json").read_text())["features"]
    base = [f for f in feats if f not in {"Slope", "Topo_Tex_21"}]

    df = pd.read_csv(processed / "class_table_29feat.csv",
                     usecols=["x", "y"] + base)
    st = pd.read_csv(processed / "slope_texture_features.csv")
    mt = pd.read_csv(processed / "multi_scale_texture.csv")
    df["Slope"] = st["Slope"].values
    df["Topo_Tex_21"] = mt["Topo_Tex_21"].values
    df = df.dropna().sample(N_SAMPLE, random_state=SEED).reset_index(drop=True)
    xs, ys = df["x"].to_numpy(), df["y"].to_numpy()

    paths = {f: interim / f"{f}.tif" for f in feats}
    raster = {}
    print(f"{'feature':18s} {'mismatch':>9s} {'compared':>9s} {'max |diff|':>12s}")
    n_bad_features = 0
    for f in feats:
        raster[f] = sample_raster(paths[f], xs, ys)
        bad, n, mx = compare(df[f].to_numpy(), raster[f])
        flag = "  <-- DIFFERENT" if bad > 0.001 * max(n, 1) else ""
        n_bad_features += bool(flag)
        print(f"{f:18s} {bad:9d} {n:9d} {mx:12.4g}{flag}")

    model = joblib.load(model_dir / "XGBoost_model.joblib")
    X_table = df[feats].to_numpy()
    X_raster = np.column_stack([raster[f] for f in feats])
    ok = np.isfinite(X_raster).all(axis=1)
    p_table = model.predict(X_table[ok])
    p_raster = model.predict(X_raster[ok])
    agree = float((p_table == p_raster).mean())
    print(f"\nPredictions identical on {agree:.4%} of {int(ok.sum()):,} sampled pixels")
    print("RESULT:", "rasters and table are consistent" if n_bad_features == 0 and agree > 0.999
          else "INCONSISTENT: rebuild the rasters / table before using the map")


if __name__ == "__main__":
    main()
