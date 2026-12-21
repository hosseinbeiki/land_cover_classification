"""
Diagnostic: how did the offset correction change the feature distributions?

Compares the old class table (before the BOA-offset fix) with the new one,
pixel by pixel (same pixel_id), for the water class and a random sample of the
other classes. It answers why the SVM lost its water class (F1 0.98 -> 0.24)
while the tree models did not change: the SVM is sensitive to heavy-tailed and
clipped features, trees are not.

Usage:
    python -m src.evaluation.diag_offset_effect
Output:
    experiments/T09/diag_offset_effect.csv  (+ printed summary)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "data" / "processed" / "class_table_29feat_old.csv"
NEW = ROOT / "data" / "processed" / "class_table_29feat.csv"
OUT = ROOT / "experiments" / "T09" / "diag_offset_effect.csv"

BASE = ["pixel_id", "class_id", "class_name", "x", "y", "worldcover_value"]
CHUNK = 500_000
OTHER_FRACTION = 0.01
RAW_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
SEED = 42


def load_subset(path, rng_seed=SEED):
    rng = np.random.default_rng(rng_seed)
    parts = []
    for chunk in pd.read_csv(path, chunksize=CHUNK):
        water = chunk["class_name"] == "water"
        keep = water | (rng.random(len(chunk)) < OTHER_FRACTION)
        parts.append(chunk[keep])
    return pd.concat(parts, ignore_index=True)


def summarize(old, new, label):
    feats = [c for c in old.columns if c not in BASE]
    rows = []
    for f in feats:
        o, n = old[f].astype(float), new[f].astype(float)
        iqr = (o.quantile(0.75) - o.quantile(0.25)) or 1e-9
        rows.append({
            "class": label, "feature": f,
            "old_median": o.median(), "new_median": n.median(),
            "shift_in_old_IQR": (n.median() - o.median()) / iqr,
            "old_p1": o.quantile(0.01), "new_p1": n.quantile(0.01),
            "old_p99": o.quantile(0.99), "new_p99": n.quantile(0.99),
            "old_std": o.std(), "new_std": n.std(),
            "std_ratio_new_over_old": (n.std() / o.std()) if o.std() else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    print("Loading subsets (water + 1% of other classes)...")
    old = load_subset(OLD).set_index("pixel_id").sort_index()
    new = load_subset(NEW).set_index("pixel_id").sort_index()
    common = old.index.intersection(new.index)
    old, new = old.loc[common], new.loc[common]
    print(f"Pixels compared: {len(common):,}")

    results = []
    for cls in ["water", "vegetation", "built_up", "bare_land"]:
        mask = old["class_name"] == cls
        if mask.any():
            o = old[mask].reset_index(drop=True)
            n = new[mask].reset_index(drop=True)
            results.append(summarize(o, n, cls))
    res = pd.concat(results, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)

    print("\nShare of pixels at the clipped minimum (DN <= 1) after the fix:")
    for cls in ["water", "vegetation", "built_up", "bare_land"]:
        sub = new[new["class_name"] == cls]
        shares = {b: float((sub[b] <= 1.0).mean()) for b in RAW_BANDS if b in sub.columns}
        print(f"  {cls:11s} " + "  ".join(f"{b}:{v:.1%}" for b, v in shares.items()))

    w = res[res["class"] == "water"].copy()
    w["abs_shift"] = w["shift_in_old_IQR"].abs()
    print("\nWater: features with the largest median shift (in old IQRs):")
    print(w.sort_values("abs_shift", ascending=False)
            .head(10)[["feature", "old_median", "new_median", "shift_in_old_IQR",
                       "std_ratio_new_over_old"]].to_string(index=False))
    print("\nWater: features whose spread grew the most (std new / old):")
    print(w.sort_values("std_ratio_new_over_old", ascending=False)
            .head(8)[["feature", "old_p1", "new_p1", "old_p99", "new_p99",
                      "std_ratio_new_over_old"]].to_string(index=False))
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
