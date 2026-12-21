import os
import sys
import numpy as np
import geopandas as gpd
import rasterio
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config, get_path

# ============================================================
# Configuration
# ============================================================
CONFIG_PATH = "configs/config.yaml"
config = load_config(CONFIG_PATH)
LC_PATH = get_path(config, "results") / "maps" / "landcover_map.tif"
CONF_PATH = get_path(config, "results") / "maps" / "confidence_map.tif"
OUTPUT_DIR = Path("docs/figures/cartography")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Helper: Add North Arrow & Scale Bar
# ============================================================
def add_cartographic_elements(ax, xlim, ylim):
    # North Arrow
    ax.annotate('N', xy=(0.95, 0.92), xytext=(0.95, 0.82),
                xycoords='axes fraction', textcoords='axes fraction',
                ha='center', va='center', fontsize=16, fontweight='bold',
                arrowprops=dict(facecolor='black', width=3, headwidth=10))
    
    # Scale Bar (10 km)
    x_start = xlim[0] + (xlim[1] - xlim[0]) * 0.05
    y_start = ylim[0] + (ylim[1] - ylim[0]) * 0.05
    ax.plot([x_start, x_start + 10000], [y_start, y_start], color='black', linewidth=3)
    ax.text(x_start + 5000, y_start + 500, '10 km', ha='center', va='bottom', fontsize=10)

# ============================================================
# 1. Map Land Cover (Figure 4 replacement)
# ============================================================
print("Generating Map 1 (Land Cover)...")
with rasterio.open(LC_PATH) as src:
    lc = src.read(1)
    bounds = src.bounds
    lc_masked = np.ma.masked_where(lc == 255, lc)

VINTAGE_COLORS = ["#8eb1c2", "#8a9a5b", "#c08b6b", "#e3d5c8"]
cmap = ListedColormap(VINTAGE_COLORS)

fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
ax.imshow(lc_masked, cmap=cmap, extent=extent, origin="upper", vmin=0, vmax=3)
ax.set_title("Land Cover Classification of Tehran (2025)", fontsize=16, pad=15)
ax.set_xlabel("UTM Easting (m)")
ax.set_ylabel("UTM Northing (m)")
ax.grid(True, linestyle='--', alpha=0.5)

add_cartographic_elements(ax, [bounds.left, bounds.right], [bounds.bottom, bounds.top])

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=VINTAGE_COLORS[0], label='Water'),
    Patch(facecolor=VINTAGE_COLORS[1], label='Vegetation'),
    Patch(facecolor=VINTAGE_COLORS[2], label='Built-up'),
    Patch(facecolor=VINTAGE_COLORS[3], label='Bare Land'),
]
ax.legend(handles=legend_elements, loc="lower right", title="Class", framealpha=1)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Fig4_LandCover_Professional.png")
plt.close()

# ============================================================
# 2. Confidence Map (Figure 5 replacement)
# ============================================================
print("Generating Map 2 (Confidence)...")
with rasterio.open(CONF_PATH) as src:
    conf = src.read(1)
    bounds = src.bounds
    conf_masked = np.ma.masked_where(conf == 255, conf)

fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
im = ax.imshow(conf_masked, cmap="viridis", extent=extent, origin="upper", vmin=0, vmax=100)
ax.set_title("Prediction Confidence (%)", fontsize=16, pad=15)
ax.set_xlabel("UTM Easting (m)")
ax.set_ylabel("UTM Northing (m)")
ax.grid(True, linestyle='--', alpha=0.5)

add_cartographic_elements(ax, [bounds.left, bounds.right], [bounds.bottom, bounds.top])

cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Confidence (%)")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "Fig5_Confidence_Professional.png")
plt.close()

print("Figures generated successfully in:", OUTPUT_DIR.resolve())
