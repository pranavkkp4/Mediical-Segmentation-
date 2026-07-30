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
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center",
            fontsize=11, weight="bold", linespacing=1.25)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18,
                                 color="#374151", linewidth=1.6))


def main():
    ensure_dirs()
    fig, ax = plt.subplots(figsize=(14, 8), dpi=200)
    ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.axis("off")
    ax.text(7, 7.45, "Uncertainty-Aware MRI Segmentation",
            ha="center", va="center", fontsize=21, weight="bold", color="#111827")
    ax.text(7, 6.95, "A quality-assurance workflow for reliable radiomics",
            ha="center", va="center", fontsize=12.5, color="#475569")
    boxes = [(0.45, 2.85, 2.2, 1.65, "Input MRI slice\n(clean or degraded)", "#dbeafe"),
             (3.15, 2.85, 2.2, 1.65, "Attention U-Net\n+ MC dropout", "#dcfce7"),
             (5.85, 2.85, 2.45, 1.65, "Segmentation mask\n+ uncertainty map", "#fef3c7"),
             (10.05, 4.05, 3.25, 1.2, "Low uncertainty\nAutomated output", "#d1fae5"),
             (10.05, 1.95, 3.25, 1.2, "High uncertainty\nExpert review", "#fee2e2")]
    for args in boxes: box(ax, args[:4], args[4], args[5])
    arrow(ax, (2.65, 3.675), (3.15, 3.675))
    arrow(ax, (5.35, 3.675), (5.85, 3.675))
    arrow(ax, (8.3, 4.05), (10.05, 4.65))
    arrow(ax, (8.3, 3.3), (10.05, 2.55))
    ax.text(9.15, 5.25, "Selective routing", ha="center", fontsize=12, color="#374151",
            weight="bold")
    ax.text(7, 0.65, "Predictive entropy flags unreliable masks for expert review.",
            ha="center", fontsize=13.5, color="#374151")
    fig.savefig(FIGS_DIR / "graphical_abstract.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIGS_DIR / "graphical_abstract.pdf", bbox_inches="tight", pad_inches=0.05)
    print("wrote graphical abstract")


if __name__ == "__main__":
    main()
