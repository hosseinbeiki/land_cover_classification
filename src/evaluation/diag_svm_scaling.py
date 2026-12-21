"""
Diagnostic: why did the SVM lose the water class after the offset fix?

Fits the same SVM (RBF, C=10, gamma='scale', class_weight='balanced', 20,000
training samples) on the development pool with different preprocessing, and
scores each variant on a random sample of the independent test set.

Variants
  A_standard        StandardScaler                      (current pipeline)
  B_robust          RobustScaler
  C_quantile        QuantileTransformer(normal)
  D_winsorized      clip to training 0.5-99.5 percentiles, then StandardScaler
  E_keep_all_water  StandardScaler, but the 20,000-sample budget keeps every
                    water sample (the current random cap leaves only ~300)

Usage:
    python -m src.evaluation.diag_svm_scaling
Output:
    experiments/T09/diag_svm_scaling.csv
"""

import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.estimators import Winsorizer  # noqa: E402
from src.utils.config import get_feature_names, get_path, load_and_validate  # noqa: E402

CONFIG_PATH = "configs/archive/config_baseline.yaml"
CLASSES = ["water", "vegetation", "built_up", "bare_land"]
CAPS = {"water": 5000, "bare_land": 15000, "vegetation": 30000, "built_up": 50000}
TOTAL = 20000
TEST_SAMPLE = 200_000


def make_svm(scaler):
    return Pipeline([
        ("scaler", scaler),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale",
                    class_weight="balanced", random_state=42)),
    ])


def sample_current(dev, rng):
    parts = []
    for cls in CLASSES:
        d = dev[dev["land_cover"] == cls]
        if len(d) > CAPS[cls]:
            d = d.iloc[rng.choice(len(d), CAPS[cls], replace=False)]
        parts.append(d)
    s = pd.concat(parts, ignore_index=True)
    return s.iloc[rng.choice(len(s), TOTAL, replace=False)].reset_index(drop=True)


def sample_keep_water(dev, rng):
    water = dev[dev["land_cover"] == "water"]
    water = water.iloc[rng.choice(len(water), min(len(water), CAPS["water"]), replace=False)]
    parts = [water]
    others = [c for c in CLASSES if c != "water"]
    budget = TOTAL - len(water)
    pools = {c: dev[dev["land_cover"] == c] for c in others}
    total_pool = sum(min(len(p), CAPS[c]) for c, p in pools.items())
    for c, p in pools.items():
        n = int(round(budget * min(len(p), CAPS[c]) / total_pool))
        parts.append(p.iloc[rng.choice(len(p), min(n, len(p)), replace=False)])
    return pd.concat(parts, ignore_index=True)


def main():
    config = load_and_validate(CONFIG_PATH)
    feats = get_feature_names(config)
    processed = get_path(config, "data_processed")

    print("Loading data...")
    df = pd.read_csv(processed / "class_table_29feat.csv",
                     usecols=["x", "y", "class_name"] + feats,
                     dtype={**{f: "float32" for f in feats}, "x": "float64", "y": "float64"})
    blocks = gpd.read_file(processed / "spatial_blocks.gpkg")
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")
    keep = blocks[["spatial_block_id", "is_test", "is_development", "geometry"]]
    joined = gpd.sjoin(gdf, keep, how="inner", predicate="within").drop(columns=["index_right", "geometry"])
    joined = pd.DataFrame(joined).rename(columns={"class_name": "land_cover"})
    dev = joined[joined["is_development"]].reset_index(drop=True)
    test = joined[joined["is_test"]].reset_index(drop=True)
    print(f"dev={len(dev):,}  test={len(test):,}  dev water={int((dev.land_cover == 'water').sum()):,}")

    rng = np.random.default_rng(42)
    test_s = test.iloc[rng.choice(len(test), min(TEST_SAMPLE, len(test)), replace=False)]
    Xt, yt = test_s[feats].to_numpy(), test_s["land_cover"].to_numpy()

    train_cur = sample_current(dev, np.random.default_rng(42))
    train_kw = sample_keep_water(dev, np.random.default_rng(42))
    variants = {
        "A_standard": (StandardScaler(), train_cur),
        "B_robust": (RobustScaler(), train_cur),
        "C_quantile": (QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                           subsample=100000, random_state=42), train_cur),
        "D_winsorized": (Pipeline([("w", Winsorizer()), ("s", StandardScaler())]), train_cur),
        "E_keep_all_water": (StandardScaler(), train_kw),
    }

    rows = []
    for name, (scaler, train) in variants.items():
        t0 = time.time()
        model = make_svm(scaler).fit(train[feats].to_numpy(), train["land_cover"].to_numpy())
        pred = model.predict(Xt)
        p, r, f, _ = precision_recall_fscore_support(yt, pred, labels=CLASSES, zero_division=0)
        row = {"variant": name,
               "train_water": int((train["land_cover"] == "water").sum()),
               "macro_f1": f1_score(yt, pred, labels=CLASSES, average="macro", zero_division=0),
               **{f"f1_{c}": v for c, v in zip(CLASSES, f)},
               "water_precision": p[0], "water_recall": r[0],
               "seconds": round(time.time() - t0)}
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))

    out = pd.DataFrame(rows)
    path = get_path(config, "experiments") / "T09" / "diag_svm_scaling.csv"
    out.to_csv(path, index=False)
    print("\n" + out.round(4).to_string(index=False))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
