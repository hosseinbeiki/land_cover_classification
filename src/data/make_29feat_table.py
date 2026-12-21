"""
Build the model-ready 29-feature class table from the raw 31-feature extraction.

Steps (previously done by hand; documented in T07):
  1. read data/processed/class_table_31feat.csv (output of extract_samples.py)
  2. drop rows with any missing feature value
  3. keep the first record per 10 m grid cell (sampling interval < pixel size)
  4. drop GNDVI and UI_urban (perfectly correlated with NDWI / NDBI)
  5. write data/processed/class_table_29feat.csv

Usage:
    python -m src.data.make_29feat_table
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "class_table_31feat.csv"
OUTPUT = ROOT / "data" / "processed" / "class_table_29feat.csv"
LOG = ROOT / "data" / "processed" / "make_29feat_table_log.txt"

DROP_FEATURES = ["GNDVI", "UI_urban"]
BASE_COLS = ["pixel_id", "class_id", "class_name", "x", "y", "worldcover_value"]
PIXEL_SIZE = 10.0


def main():
    df = pd.read_csv(INPUT)
    lines = [f"input rows: {len(df):,}"]

    feature_cols = [c for c in df.columns if c not in BASE_COLS]
    n0 = len(df)
    df = df.dropna(subset=feature_cols)
    lines.append(f"dropped for NaN features: {n0 - len(df):,}")

    n0 = len(df)
    cell = pd.MultiIndex.from_arrays([
        np.floor(df["x"].to_numpy() / PIXEL_SIZE).astype(np.int64),
        np.floor(df["y"].to_numpy() / PIXEL_SIZE).astype(np.int64),
    ])
    df = df[~cell.duplicated(keep="first")]
    lines.append(f"dropped duplicate 10 m cells: {n0 - len(df):,}")

    df = df.drop(columns=DROP_FEATURES)
    lines.append(f"output rows: {len(df):,}; feature columns: "
                 f"{len([c for c in df.columns if c not in BASE_COLS])}")
    lines.append("class counts:\n" + df["class_name"].value_counts().to_string())

    df.to_csv(OUTPUT, index=False)
    LOG.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
