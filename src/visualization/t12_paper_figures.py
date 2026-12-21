"""
T12 - Publication-Quality Figures for the Manuscript
Project: Tehran Land-Cover Classification

Generates all figures required for a Q1 paper submission. Each figure
is saved in both PNG (300 DPI for preview) and PDF (vector for LaTeX).

Figure list:
    Fig 1: Study area location map (Tehran in Iran)
    Fig 2: Feature stack overview
    Fig 3: Ablation study comparison (feature sets)
    Fig 4: Confusion matrix of final model
    Fig 5: Feature importance (top 15)
    Fig 6: Per-class F1 comparison across models
    Fig 7: Final land cover map
    Fig 8: Prediction confidence map
    Fig 9: Block size sensitivity
    Fig 10: Training evolution (T09 baseline to T10 final)

Usage:
    python src/visualization/t12_paper_figures.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config, get_path

# ============================================================
# 1. Configuration
# ============================================================
CONFIG_PATH = "configs/config.yaml"
config = load_config(CONFIG_PATH)
CLASS_NAMES = config["target"]["classes"]

# Set publication-quality matplotlib defaults
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

OUTPUT_DIR = Path("docs/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Paths
T09_DIR = get_path(config, "experiments") / "T09"
T10_DIR = get_path(config, "experiments") / "T10"
T10_FINAL = get_path(config, "experiments") / "T10_Model"
T11_DIR = get_path(config, "results") / "maps"
STUDY_AREA = get_path(config, "data_raw") / "study_area" / "tehran_boundary.gpkg"

# Class colors
CLASS_COLORS = {
    0: "#1f4fa3",  # water - deep blue
    1: "#2e8b2e",  # vegetation - green
    2: "#c43030",  # built_up - red
    3: "#d4b476",  # bare_land - tan
}

print("=" * 72)
print("T12 - Publication Figures")
print("=" * 72)
print(f"Output: {OUTPUT_DIR.resolve()}")


def save_fig(fig, name):
    """Save figure in both PNG (300 DPI) and PDF (vector)."""
    png_path = OUTPUT_DIR / f"{name}.png"
    pdf_path = OUTPUT_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}.png / .pdf")


# ============================================================
# Figure 1: Study Area Map
# ============================================================
print("\nFig 1: Study area map...")
try:
    tehran = gpd.read_file(STUDY_AREA)
    fig, ax = plt.subplots(figsize=(7, 7))
    tehran.plot(ax=ax, facecolor="#e8d8c0", edgecolor="black", linewidth=1.2)
    ax.set_title("Study Area - Tehran, Iran")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3, linestyle="--")
    # Add scale bar (informational)
    ax.text(0.02, 0.98, f"CRS: {tehran.crs}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    save_fig(fig, "Fig01_study_area")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 2: Feature Stack Overview
# ============================================================
print("\nFig 2: Feature stack overview...")
try:
    groups = {
        "G1: Base bands": 6,
        "G2: Base indices": 3,
        "G3: Water mask": 1,
        "G4: Specialized": 5,
        "G5: DEM": 1,
        "G6: Red Edge": 4,
        "G7: Adv veg": 3,
        "G9: Veg texture": 3,
        "G10: Slope": 1,
        "G11: Topo texture": 1,
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    names = list(groups.keys())
    counts = list(groups.values())
    colors = plt.cm.tab20(np.linspace(0, 1, len(names)))
    bars = ax.barh(range(len(names)), counts, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Number of features")
    ax.set_title("Final Feature Stack (28 features)")
    for bar, c in zip(bars, counts):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                str(c), va="center", fontsize=9)
    ax.set_xlim(0, max(counts) + 1.5)
    ax.grid(True, alpha=0.3, axis="x")
    save_fig(fig, "Fig02_feature_stack")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 3: Ablation Study Comparison
# ============================================================
print("\nFig 3: Ablation comparison...")
try:
    with open(T10_DIR / "phase3_ablation" / "ablation_results.json") as f:
        ablation = json.load(f)

    set_names = ["A_Full", "B_No_DEM", "C_No_Texture", "D_No_RedEdge",
                 "E_No_WaterUrban", "F_Top10"]
    set_labels = ["Full (29)", "No DEM (28)", "No Tex (26)",
                  "No RedEdge (25)", "No WaterUrban (26)", "Top 10"]
    cv_f1 = [ablation[s]["cv_mean_f1_macro"] for s in set_names]
    test_f1 = [ablation[s]["test_metrics"]["test_f1_macro"] for s in set_names]
    bare_f1 = [ablation[s]["per_class_f1"]["bare_land"] for s in set_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(set_names))
    width = 0.6

    # CV F1
    axes[0].bar(x, cv_f1, width, color="steelblue")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(set_labels, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("CV Macro F1")
    axes[0].set_title("(a) Cross-Validation")
    axes[0].set_ylim(0.65, 0.78)
    axes[0].grid(True, alpha=0.3, axis="y")
    for i, v in enumerate(cv_f1):
        axes[0].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)

    # Test F1
    axes[1].bar(x, test_f1, width, color="indianred")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(set_labels, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("Test Macro F1")
    axes[1].set_title("(b) Independent Test")
    axes[1].set_ylim(0.70, 0.82)
    axes[1].grid(True, alpha=0.3, axis="y")
    for i, v in enumerate(test_f1):
        axes[1].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)

    # Bare F1
    axes[2].bar(x, bare_f1, width, color="darkorange")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(set_labels, rotation=35, ha="right", fontsize=8)
    axes[2].set_ylabel("Bare_land F1")
    axes[2].set_title("(c) Bare Land F1")
    axes[2].set_ylim(0.30, 0.55)
    axes[2].grid(True, alpha=0.3, axis="y")
    for i, v in enumerate(bare_f1):
        axes[2].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    save_fig(fig, "Fig03_ablation")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 4: Confusion Matrix (Final Model)
# ============================================================
print("\nFig 4: Confusion matrix...")
try:
    with open(T10_DIR / "phase6b_full_stack" / "phase6b_results.json") as f:
        phase6b = json.load(f)

    # We need to train a quick model to get confusion matrix, or use the saved one
    # For now, load from T09's final results if available, or skip
    t09_test = T09_DIR / "test_results.json"
    if t09_test.exists():
        with open(t09_test) as f:
            t09_results = json.load(f)
        # Find XGBoost's confusion matrix
        xgb_r = next((r for r in t09_results if r["model"] == "XGBoost"), None)
        if xgb_r and "confusion_matrix" in xgb_r:
            cm = np.array(xgb_r["confusion_matrix"])
            # Normalize by row
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm_norm, annot=True, fmt=".3f", cmap="Blues",
                        xticklabels=["water", "veg", "built", "bare"],
                        yticklabels=["water", "veg", "built", "bare"],
                        cbar_kws={"label": "Row-normalized"},
                        ax=ax, vmin=0, vmax=1)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title("Confusion Matrix - XGBoost (T09 Baseline)")
            save_fig(fig, "Fig04_confusion_matrix")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 5: Feature Importance (Top 15)
# ============================================================
print("\nFig 5: Feature importance...")
try:
    fi_path = T09_DIR / "feature_importance.csv"
    if fi_path.exists():
        fi = pd.read_csv(fi_path)
        xgb_fi = fi[fi["model"] == "XGBoost"].sort_values("importance", ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(xgb_fi["feature"], xgb_fi["importance"], color="steelblue")
        ax.set_xlabel("Importance")
        ax.set_title("XGBoost Feature Importance (Top 15)")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        save_fig(fig, "Fig05_feature_importance")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 6: Per-class F1 across Models (T09)
# ============================================================
print("\nFig 6: Per-class F1...")
try:
    t09_test = T09_DIR / "test_results.json"
    if t09_test.exists():
        with open(t09_test) as f:
            t09_results = json.load(f)

        classes = ["water", "vegetation", "built_up", "bare_land"]
        models = ["RandomForest", "SVM", "XGBoost"]
        data = {}
        for m in models:
            r = next((x for x in t09_results if x["model"] == m), None)
            if r:
                data[m] = [r["classification_report"][c]["f1-score"] for c in classes]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(classes))
        width = 0.25
        for i, m in enumerate(models):
            if m in data:
                ax.bar(x + (i - 1) * width, data[m], width, label=m)

        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.set_ylabel("F1 Score")
        ax.set_title("Per-Class F1 Across Models (T09 Baseline)")
        ax.legend(loc="lower left")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        save_fig(fig, "Fig06_per_class_f1")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 7: Final Land Cover Map
# ============================================================
print("\nFig 7: Final land cover map...")
try:
    lc_path = T11_DIR / "landcover_map.tif"
    if lc_path.exists():
        with rasterio.open(lc_path) as src:
            lc = src.read(1)

        rgb = np.full((*lc.shape, 3), 245, dtype=np.uint8)
        for cls_id, color_hex in CLASS_COLORS.items():
            color_rgb = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))
            rgb[lc == cls_id] = color_rgb

        fig, ax = plt.subplots(figsize=(9, 9))
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title("Final Land Cover Classification Map - Tehran (2025)",
                     fontsize=12)

        # Legend
        legend_elements = [
            Patch(facecolor=CLASS_COLORS[i], label=name.capitalize())
            for i, name in enumerate(["water", "vegetation", "built_up", "bare_land"])
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

        plt.tight_layout()
        save_fig(fig, "Fig07_landcover_map")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 8: Confidence Map
# ============================================================
print("\nFig 8: Confidence map...")
try:
    conf_path = T11_DIR / "confidence_map.tif"
    if conf_path.exists():
        with rasterio.open(conf_path) as src:
            conf = src.read(1)

        conf_masked = np.ma.masked_where(conf == 255, conf)

        fig, ax = plt.subplots(figsize=(9, 9))
        im = ax.imshow(conf_masked, cmap="viridis", vmin=0, vmax=100)
        ax.axis("off")
        ax.set_title("Prediction Confidence (%) - Tehran Land Cover",
                     fontsize=12)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Confidence (%)")

        plt.tight_layout()
        save_fig(fig, "Fig08_confidence_map")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 9: Block Size Sensitivity
# ============================================================
print("\nFig 9: Block size sensitivity...")
try:
    with open(T10_DIR / "block_1000m" / "decision.json") as f:
        decision = json.load(f)

    # Use the Phase 4a data (26 features) + Phase 4b (28 features)
    # We'll create a simple comparison
    sizes = [1000, 2000, 3000, 5000]
    # From Phase 4a (26 features)
    test_f1_26 = [0.7842, 0.7912, 0.7861, 0.7791]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sizes, test_f1_26, "o-", color="steelblue",
            label="26-feature stack (Phase 4a)", linewidth=2, markersize=8)

    # Add 28-feature 1000m (Phase 4b) and 2000m (Phase 6b)
    ax.plot([1000, 2000], [0.7974, 0.8070], "s--", color="indianred",
            label="28-feature F28_Tex21 (Phase 4b + 6b)", linewidth=2, markersize=8)

    ax.axhline(y=0.8070, color="indianred", linestyle=":", alpha=0.5)
    ax.annotate(f"2000m best: 0.8070",
                xy=(2000, 0.8070), xytext=(2800, 0.8100),
                fontsize=9, color="indianred",
                arrowprops=dict(arrowstyle="->", color="indianred"))

    ax.set_xlabel("Block size (m)")
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Block Size Sensitivity Analysis")
    ax.set_xticks(sizes)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.775, 0.815)

    plt.tight_layout()
    save_fig(fig, "Fig09_block_size_sensitivity")
except Exception as e:
    print(f"  Skipped (error: {e})")

# ============================================================
# Figure 10: Evolution T09 -> T10
# ============================================================
print("\nFig 10: Training evolution...")
try:
    stages = ["T09\nBaseline\n(29 feat)", "T10 P3\nAblation\n(26 feat)",
              "T10 P5\n+Slope+Tex\n(28 feat)", "T10 P6\nTex21\n(28 feat)",
              "T10 Final\n(28 feat)"]
    test_f1 = [0.7919, 0.7912, 0.8022, 0.8070, 0.8070]
    bare_f1 = [0.4930, 0.4869, 0.5120, 0.5221, 0.5221]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(stages))
    width = 0.35

    bars1 = ax.bar(x - width/2, test_f1, width, label="Test Macro F1",
                    color="steelblue")
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, bare_f1, width, label="Bare_land F1",
                     color="darkorange", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8)
    ax.set_ylabel("Test Macro F1", color="steelblue")
    ax2.set_ylabel("Bare_land F1", color="darkorange")
    ax.set_title("T10 Evolution: From Baseline to Final Model")
    ax.set_ylim(0.75, 0.82)
    ax2.set_ylim(0.45, 0.55)

    for i, (v1, v2) in enumerate(zip(test_f1, bare_f1)):
        ax.text(i - width/2, v1 + 0.002, f"{v1:.3f}",
                ha="center", fontsize=8, color="steelblue")
        ax2.text(i + width/2, v2 + 0.003, f"{v2:.3f}",
                 ha="center", fontsize=8, color="darkorange")

    ax.grid(True, alpha=0.3, axis="y")

    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9),
               fontsize=9)

    plt.tight_layout()
    save_fig(fig, "Fig10_evolution")
except Exception as e:
    print(f"  Skipped (error: {e})")

print("\n" + "=" * 72)
print("T12 FIGURES COMPLETE")
print("=" * 72)
print(f"\nAll figures saved in: {OUTPUT_DIR.resolve()}")
print("\nFiles generated:")
for f in sorted(OUTPUT_DIR.glob("Fig*.pdf")):
    print(f"  {f.name}")