"""Create clean-versus-corrupted Attention U-Net gate-coefficient maps."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from corruptions import apply_corruption
from models import AttentionGate, build
from paths import DATASET_PATH, FIGS_DIR, RESULTS_DIR, ensure_dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice-index", type=int, default=None)
    args = parser.parse_args()
    ensure_dirs()
    data = np.load(DATASET_PATH)
    candidate = np.where((data["split"] == 2) & (data["labels"].reshape(len(data["labels"]), -1).max(1) > 0))[0]
    index = int(candidate[len(candidate) // 2] if args.slice_index is None else args.slice_index)
    model = build("attn", base=12, p_drop=0.1)
    model.load_state_dict(torch.load(RESULTS_DIR / "attn_best.pt", map_location="cpu"))
    model.eval()
    gates = [module for module in model.modules() if isinstance(module, AttentionGate)]
    image = data["images"][index].astype(np.float32)
    conditions = [("Clean", image),
                  ("Gaussian noise, severity 3", apply_corruption(image, "gaussian_noise", 3,
                                                                    np.random.default_rng(913))),
                  ("Contrast shift, severity 3", apply_corruption(image, "contrast_shift", 3,
                                                                    np.random.default_rng(914)))]
    fig, axes = plt.subplots(3, 2, figsize=(6.8, 7.2))
    for row, (label, item) in enumerate(conditions):
        with torch.no_grad():
            model(torch.from_numpy(item[None]))
        # dec4 is the coarsest gate, where semantic suppression is strongest.
        alpha = gates[0].last_alpha
        alpha = F.interpolate(alpha, size=item.shape[-2:], mode="bilinear", align_corners=False)[0, 0].numpy()
        axes[row, 0].imshow(item[3], cmap="gray")
        axes[row, 0].set_title(f"{label}: FLAIR", fontsize=9)
        axes[row, 1].imshow(item[3], cmap="gray")
        im = axes[row, 1].imshow(alpha, cmap="magma", alpha=0.72, vmin=0, vmax=1)
        axes[row, 1].set_title(f"{label}: gate coefficient $\\alpha^{{l}}$", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    fig.colorbar(im, ax=axes[:, 1], fraction=0.025, pad=0.02, label="Attention coefficient")
    fig.subplots_adjust(left=0.03, right=0.91, bottom=0.03, top=0.96, hspace=0.25, wspace=0.05)
    fig.savefig(FIGS_DIR / "fig9_attention_gates.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "fig9_attention_gates.png", dpi=300, bbox_inches="tight")
    print(f"wrote attention maps for slice {index}")


if __name__ == "__main__":
    main()
