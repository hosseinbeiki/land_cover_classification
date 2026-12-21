"""
Authoritative test-set report for the final model.

Recomputes everything from the saved final model and the independent test set
(no cached JSON): per-class precision / recall / F1, confusion matrix, and
block-bootstrap 95% confidence intervals (the 40 test blocks are resampled with
replacement, which respects the spatial clustering of the test pixels).

Usage:
    python -m src.evaluation.final_model_report
Output:
    experiments/T10_Model/final_test_report.json
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_path, load_and_validate  # noqa: E402

CONFIG_PATH = "configs/archive/config_baseline.yaml"
CLASSES = ["water", "vegetation", "built_up", "bare_land"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
N_BOOT = 2000
SEED = 42


def metrics_from_cm(cm):
    """Accuracy, macro F1 and per-class precision / recall / F1 from a confusion
    matrix (rows = true class, columns = predicted class)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(cm.sum(axis=0) > 0, tp / cm.sum(axis=0), 0.0)
        recall = np.where(cm.sum(axis=1) > 0, tp / cm.sum(axis=1), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "precision": precision, "recall": recall, "f1": f1,
    }


def block_bootstrap(block_cms, n_boot=N_BOOT, seed=SEED):
    """Resample test blocks with replacement and return percentile CIs."""
    rng = np.random.default_rng(seed)
    n = len(block_cms)
    stats = {"accuracy": [], "macro_f1": [], **{f"f1_{c}": [] for c in CLASSES},
             "bare_land_precision": [], "bare_land_recall": []}
    for _ in range(n_boot):
        cm = block_cms[rng.integers(0, n, n)].sum(axis=0)
        m = metrics_from_cm(cm)
        stats["accuracy"].append(m["accuracy"])
        stats["macro_f1"].append(m["macro_f1"])
        for i, c in enumerate(CLASSES):
            stats[f"f1_{c}"].append(m["f1"][i])
        stats["bare_land_precision"].append(m["precision"][3])
        stats["bare_land_recall"].append(m["recall"][3])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in stats.items()}


def main():
    config = load_and_validate(CONFIG_PATH)
    processed = get_path(config, "data_processed")
    model_dir = get_path(config, "experiments") / "T10_Model"

    with open(model_dir / "feature_stack_final.json") as f:
        feats = json.load(f)["features"]
    base = [f for f in feats if f not in {"Slope", "Topo_Tex_21"}]
    print(f"Final features: {len(feats)}")

    df = pd.read_csv(processed / "class_table_29feat.csv",
                     usecols=["x", "y", "class_name"] + base,
                     dtype={**{c: "float32" for c in base}, "x": "float64", "y": "float64"})
    st = pd.read_csv(processed / "slope_texture_features.csv")
    mt = pd.read_csv(processed / "multi_scale_texture.csv")
    assert len(df) == len(st) == len(mt)
    assert np.allclose(df["x"].values[:100], st["x"].values[:100])
    assert np.allclose(df["x"].values[:100], mt["x"].values[:100])
    df["Slope"] = st["Slope"].values
    df["Topo_Tex_21"] = mt["Topo_Tex_21"].values
    df = df.dropna(subset=["Slope", "Topo_Tex_21"]).reset_index(drop=True)

    blocks = gpd.read_file(processed / "spatial_blocks.gpkg")
    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32639")
    keep = blocks.loc[blocks["is_test"], ["spatial_block_id", "geometry"]]
    test = pd.DataFrame(gpd.sjoin(pts, keep, how="inner", predicate="within")
                        .drop(columns=["index_right", "geometry"])).reset_index(drop=True)
    print(f"Independent test: {len(test):,} samples, "
          f"{test['spatial_block_id'].nunique()} blocks")

    model = joblib.load(model_dir / "XGBoost_model.joblib")
    y_true = test["class_name"].map(CLASS_ID).to_numpy()
    y_pred = np.asarray(model.predict(test[feats].to_numpy())).astype(int)

    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    m = metrics_from_cm(cm)

    block_ids = test["spatial_block_id"].to_numpy()
    uniq, inv = np.unique(block_ids, return_inverse=True)
    block_cms = np.zeros((len(uniq), 4, 4), dtype=np.int64)
    np.add.at(block_cms, (inv, y_true, y_pred), 1)
    ci = block_bootstrap(block_cms)

    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())
    print(f"\nAccuracy {m['accuracy']:.4f}  CI95 {ci['accuracy']}")
    print(f"Macro F1 {m['macro_f1']:.4f}  CI95 {ci['macro_f1']}")
    print(f"Macro precision {m['macro_precision']:.4f}  macro recall {m['macro_recall']:.4f}")
    print("\nclass        precision  recall   F1      F1 CI95        support")
    for i, c in enumerate(CLASSES):
        print(f"{c:11s}  {m['precision'][i]:.4f}    {m['recall'][i]:.4f}   {m['f1'][i]:.4f}  "
              f"[{ci[f'f1_{c}'][0]:.4f}, {ci[f'f1_{c}'][1]:.4f}]  {int(cm[i].sum()):,}")

    out = {
        "n_test_samples": int(len(test)), "n_test_blocks": int(len(uniq)),
        "bootstrap": {"n_boot": N_BOOT, "unit": "test block", "seed": SEED},
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
        "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
        "per_class": {c: {"precision": float(m["precision"][i]), "recall": float(m["recall"][i]),
                          "f1": float(m["f1"][i]), "support": int(cm[i].sum())}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(), "classes": CLASSES, "ci95": ci,
    }
    path = model_dir / "final_test_report.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
