"""
Recompute the Water_Mask column of class_table_29feat.csv.

After the BOA-offset correction the water thresholds must be expressed on
corrected values (B11 < 1500 and B2 < 800, i.e. the previous 2500 / 1800 minus
the 1000 offset). Water_Mask is a deterministic function of columns that are
already in the table (NDWI, B11, B2), so the table can be updated without
re-extracting any raster:

    Water_Mask = (NDWI > 0) & (B11 < 1500) & (B2 < 800)

The Water_Mask raster used by t11_predict must be rebuilt with
`python -m src.features.build_feature_stack` so that training and prediction
use the same definition.

Usage:
    python -m src.data.recompute_water_mask
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data" / "processed" / "class_table_29feat.csv"
TMP = TABLE.with_suffix(".tmp")

B11_THRESHOLD = 1500.0
B2_THRESHOLD = 800.0
CHUNK = 500_000


def main():
    if TMP.exists():
        TMP.unlink()
    n = changed = 0
    stats = {}
    first = True
    for chunk in pd.read_csv(TABLE, chunksize=CHUNK):
        new = ((chunk["NDWI"] > 0) & (chunk["B11"] < B11_THRESHOLD)
               & (chunk["B2"] < B2_THRESHOLD)).astype("float32")
        changed += int((new != chunk["Water_Mask"]).sum())
        chunk["Water_Mask"] = new
        for cls, g in chunk.groupby("class_name"):
            s = stats.setdefault(cls, [0, 0])
            s[0] += len(g)
            s[1] += int(g["Water_Mask"].sum())
        n += len(chunk)
        chunk.to_csv(TMP, mode="w" if first else "a", header=first, index=False)
        first = False
    TMP.replace(TABLE)

    print(f"rows: {n:,}; Water_Mask values changed: {changed:,}")
    for cls, (tot, flagged) in stats.items():
        print(f"  {cls:11s} flagged as water: {flagged:,} of {tot:,} ({flagged / tot:.3%})")


if __name__ == "__main__":
    main()
