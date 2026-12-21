"""
Generate QA Summary Figure for T05 — Reference Dataset.

Produces figures/reference_qa_summary.png with:
1. Bar chart: Class distribution (full 7.5M dataset)
2. Bar chart: QA Audit Sample results (200 pixels)
3. Pie chart: Class share (full dataset)

Reference: T05 — Reference Label Construction & Quality Assurance
Usage:
    python -m src.evaluation.generate_qa_summary
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils.config import load_config


# ==============================================================
# Data (from T05 final results)
# ==============================================================

# Full dataset (7,550,040 pixels)
FULL_CLASSES = ["built_up", "vegetation", "bare_land", "water"]
FULL_COUNTS = [6_260_220, 1_062_080, 206_504, 21_236]
FULL_COLORS = ["#C4444C", "#3EB43E", "#C8A878", "#1E78C8"]

# QA Audit Sample (200 pixels)
QA_LABELS = [
    "Confirmed Stable",
    "Rejected False Alarms",
    "Confirmed True Changes",
    "Unresolved",
]
QA_COUNTS = [186, 11, 3, 0]
QA_COLORS = ["#3EB43E", "#F0B030", "#C4444C", "#888888"]


# ==============================================================
# Plot
# ==============================================================

def generate_summary() -> Path:
    """Generate and save the QA summary figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # --- Plot 1: Class distribution (full dataset, log scale) ---
    ax1 = axes[0]
    bars1 = ax1.bar(
        FULL_CLASSES, FULL_COUNTS, color=FULL_COLORS,
        edgecolor="black", linewidth=0.8,
    )
    ax1.set_title(
        "Class Distribution — Full Dataset\n(7,550,040 pixels)",
        fontsize=12, fontweight="bold",
    )
    ax1.set_ylabel("Pixel Count", fontsize=11)
    ax1.set_yscale("log")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, count in zip(bars1, FULL_COUNTS):
        pct = 100 * count / sum(FULL_COUNTS)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            f"{count:,}\n({pct:.2f}%)",
            ha="center", va="bottom", fontsize=9,
        )

    # --- Plot 2: QA Audit Sample results ---
    ax2 = axes[1]
    bars2 = ax2.bar(
        QA_LABELS, QA_COUNTS, color=QA_COLORS,
        edgecolor="black", linewidth=0.8,
    )
    ax2.set_title(
        "QA Audit Sample — Results\n(200 pixels, Seed = 42)",
        fontsize=12, fontweight="bold",
    )
    ax2.set_ylabel("Pixel Count", fontsize=11)
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.set_ylim(0, 210)

    for bar, count in zip(bars2, QA_COUNTS):
        pct = 100 * count / sum(QA_COUNTS)
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{count}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9,
        )

    # --- Plot 3: Pie chart (full dataset share) ---
    ax3 = axes[2]
    ax3.pie(
        FULL_COUNTS,
        labels=FULL_CLASSES,
        colors=FULL_COLORS,
        autopct=lambda pct: f"{pct:.2f}%",
        startangle=90,
        textprops={"fontsize": 10},
        wedgeprops={"edgecolor": "black", "linewidth": 0.8},
    )
    ax3.set_title(
        "Class Share — Full Dataset",
        fontsize=12, fontweight="bold",
    )

    # --- Overall figure ---
    fig.suptitle(
        "T05 — Reference Dataset QA Summary",
        fontsize=15, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    # --- Save ---
    cfg = load_config()
    output_path = Path(cfg["paths"]["figures"]) / "reference_qa_summary.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_path, dpi=200, bbox_inches="tight", facecolor="white",
    )
    plt.close()

    print(f"✅ Saved: {output_path.resolve()}")
    return output_path


def main() -> None:
    print("=" * 60)
    print("📊 Generating QA Summary Figure")
    print("=" * 60)
    generate_summary()
    print("=" * 60)


if __name__ == "__main__":
    main()