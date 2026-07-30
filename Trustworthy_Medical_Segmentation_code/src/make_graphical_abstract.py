"""Generate the Elsevier graphical abstract as a high-resolution PNG and PDF."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from paths import FIGS_DIR, ensure_dirs


def box(ax, xy, text, color):
    x, y, width, height = xy
    patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025",
                           facecolor=color, edgecolor="#1f2937", linewidth=1.2)
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=12,
            weight="bold", wrap=True)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18,
                                 color="#374151", linewidth=1.6))


def main():
    ensure_dirs()
    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150)
    ax.set_xlim(0, 13.33); ax.set_ylim(0, 7.5); ax.axis("off")
    ax.text(6.665, 7.05, "Uncertainty-Aware MRI Segmentation Under Clinical Degradation",
            ha="center", va="center", fontsize=20, weight="bold", color="#111827")
    boxes = [(0.45, 2.25, 2.55, 2.25, "Input MRI slice\\n(clean or degraded)", "#dbeafe"),
             (3.55, 2.25, 2.55, 2.25, "Attention U-Net\\n+ MC dropout", "#dcfce7"),
             (6.65, 2.25, 2.55, 2.25, "Segmentation mask\\n+ uncertainty map", "#fef3c7"),
             (9.75, 3.25, 2.9, 1.25, "Low uncertainty\\nAutomated output", "#d1fae5"),
             (9.75, 1.45, 2.9, 1.25, "High uncertainty\\nNeuroradiologist review", "#fee2e2")]
    for args in boxes: box(ax, args[:4], args[4], args[5])
    arrow(ax, (3.0, 3.375), (3.55, 3.375)); arrow(ax, (6.1, 3.375), (6.65, 3.375))
    arrow(ax, (9.2, 3.55), (9.75, 3.85)); arrow(ax, (9.2, 3.1), (9.75, 2.1))
    ax.text(10.95, 5.05, "Selective routing", ha="center", fontsize=12, color="#374151")
    ax.text(6.665, 0.55, "Predictive entropy flags unreliable masks for expert review.",
            ha="center", fontsize=14, color="#374151")
    fig.savefig(FIGS_DIR / "graphical_abstract.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIGS_DIR / "graphical_abstract.pdf", bbox_inches="tight", pad_inches=0.05)
    print("wrote graphical abstract")


if __name__ == "__main__":
    main()
