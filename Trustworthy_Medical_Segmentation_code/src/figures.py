"""Generate all paper figures (Figs 1-8) from real experiment results.

Reads results/results.json, results/raw_mc.npz, data/dataset.npz.
Writes PDF+PNG to figs/.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import ndimage
from paths import DATASET_PATH, FIGS_DIR, RESULTS_DIR, ensure_dirs

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "figure.dpi": 200, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})

RES = RESULTS_DIR
FIGS = FIGS_DIR
ensure_dirs()

R = json.load(open(RES / "results.json"))
d = np.load(DATASET_PATH)
labels, split, patient = d["labels"], d["split"], d["patient"]
stats = json.loads(str(d["stats"]))

CNAMES = ["gaussian_noise", "motion_blur", "defocus_blur", "low_resolution",
          "contrast_shift", "brightness_shift", "occlusion", "jpeg_compression"]
SHORT = ["Gauss.", "Motion", "Defoc.", "LowRes", "Contr.", "Bright", "Occl.", "JPEG"]
C_UNET, C_ATTN = "#c0392b", "#2471a3"


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


# ---------------- Fig 1: dataset distribution ----------------
def fig1():
    # This is a two-panel, full-width figure.  The earlier 3.5-inch canvas made
    # both panel titles and the class labels collide after paper insertion.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25))
    pids = np.unique(patient)
    has = [(labels[patient == p].reshape(len(np.where(patient==p)[0]), -1).max(axis=1) > 0).any()
           for p in pids]
    axes[0].bar(["Tumor", "Healthy"], [sum(has), len(has) - sum(has)],
                color=["#2471a3", "#aed6f1"], edgecolor="black", linewidth=0.5)
    axes[0].set_ylabel("Volumes")
    axes[0].set_title("(a) Tumor-bearing volumes")
    fr = stats["class_pixel_frac"]
    vals = [fr["0"], fr["1"], fr["2"], fr["4"]]
    axes[1].bar(["Background", "NCR/NET", "Edema", "Enh."], vals,
                color=["#808b96", "#c0392b", "#27ae60", "#e67e22"],
                edgecolor="black", linewidth=0.5)
    axes[1].set_ylabel("Pixel fraction")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Slice-level pixel fractions")
    axes[1].tick_params(axis="x", labelrotation=0)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.20, top=0.84, wspace=0.34)
    save(fig, "fig1_dataset")


# ---------------- Fig 2: severity-3 bar chart ----------------
def fig2():
    # Eight category labels and a two-entry legend need a full-width canvas.
    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    x = np.arange(len(CNAMES))
    w = 0.38
    u = [R["sweep"]["unet"][f"{c}_3"] for c in CNAMES]
    a = [R["sweep"]["attn"][f"{c}_3"] for c in CNAMES]
    cu, ca = R["clean"]["unet"]["WT_dice"], R["clean"]["attn"]["WT_dice"]
    ax.bar(x - w / 2, u, w, label="U-Net", color=C_UNET, edgecolor="black", linewidth=0.4)
    ax.bar(x + w / 2, a, w, label="Attention U-Net", color=C_ATTN, edgecolor="black", linewidth=0.4)
    ax.axhline(cu, color=C_UNET, ls="--", lw=0.8, alpha=0.7)
    ax.axhline(ca, color=C_ATTN, ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(SHORT)
    ax.set_ylabel("Whole-tumor Dice")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False,
              ncol=2, columnspacing=2.0)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.20, top=0.82)
    save(fig, "fig2_corruption_bars")
    return u, a, cu, ca


# ---------------- Fig 3: severity progression ----------------
def fig3():
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    show = ["gaussian_noise", "motion_blur", "low_resolution", "contrast_shift",
            "brightness_shift", "occlusion"]
    marks = ["o", "s", "^", "D", "v", "P"]
    labels = ["Gauss.", "Motion", "LowRes", "Contr.", "Bright", "Occl."]
    colors = plt.cm.tab10(np.arange(len(show)))
    for c, m, lab, color in zip(show, marks, labels, colors):
        ax.plot(range(1, 6), [R["sweep"]["attn"][f"{c}_{i}"] for i in range(1, 6)],
                marker=m, ms=4, lw=1.35, color=color)
        ax.plot(range(1, 6), [R["sweep"]["unet"][f"{c}_{i}"] for i in range(1, 6)],
                marker=m, ms=4, lw=1.1, ls="--", color=color, alpha=0.72)
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Whole-tumor Dice")
    ax.set_xticks(range(1, 6))
    corruption_handles = [
        Line2D([0], [0], color=color, marker=marker, lw=1.3, label=label)
        for color, marker, label in zip(colors, marks, labels)
    ]
    style_handles = [
        Line2D([0], [0], color="black", lw=1.4, label="Attention U-Net"),
        Line2D([0], [0], color="black", lw=1.2, ls="--", label="U-Net"),
    ]
    ax.legend(handles=corruption_handles + style_handles, frameon=False, ncol=4,
              loc="lower center", bbox_to_anchor=(0.5, 1.01),
              columnspacing=1.4, handlelength=2.2)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="0.9", linewidth=0.6)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.18, top=0.76)
    save(fig, "fig3_severity")


# ---------------- Fig 4: radar + heatmap ----------------
def fig4():
    fig = plt.figure(figsize=(7.0, 3.25))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], left=0.06, right=0.93,
                            bottom=0.13, top=0.78, wspace=0.48)
    ax1 = fig.add_subplot(grid[0, 0], polar=True)
    ang = np.linspace(0, 2 * np.pi, len(CNAMES), endpoint=False).tolist()
    ang += ang[:1]
    for name, col, lab in (("unet", C_UNET, "U-Net"), ("attn", C_ATTN, "Attention U-Net")):
        vals = [R["sweep"][name][f"{c}_3"] for c in CNAMES]
        vals += vals[:1]
        ax1.plot(ang, vals, color=col, lw=1.4, label=lab)
        ax1.fill(ang, vals, color=col, alpha=0.15)
    ax1.set_xticks(ang[:-1]); ax1.set_xticklabels(SHORT, fontsize=8)
    ax1.set_ylim(0, 1); ax1.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax1.tick_params(labelsize=7.5)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.17), frameon=False,
               ncol=2, columnspacing=1.3)
    ax1.set_title("(a) Robustness at severity 3", y=1.43)

    ax2 = fig.add_subplot(grid[0, 1])
    mets = ["dice", "uce", "fail_auroc", "unc_err_r"]
    mnames = ["Dice", "UCE", "FailAUC", "U-Err r"]
    data = np.array([[np.nan if R["mc"][f"attn|{c}_3"][m] is None
                      else R["mc"][f"attn|{c}_3"][m] for m in mets] for c in CNAMES])
    # Preserve undefined failure-AUROC values and the sign of correlations.
    # Treating NaN as zero would falsely report a valid score for conditions
    # where no ROC curve can be defined.
    masked = np.ma.masked_invalid(data)
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad(color="0.86")
    im = ax2.imshow(masked, cmap=cmap, aspect="auto", vmin=-1, vmax=1)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(mnames, fontsize=8)
    ax2.set_yticks(range(len(CNAMES))); ax2.set_yticklabels(SHORT, fontsize=8)
    for i in range(len(CNAMES)):
        for j in range(4):
            value = data[i, j]
            if np.isnan(value):
                label, color = "--", "0.25"
            else:
                rgba = im.cmap(im.norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                label, color = f"{value:.2f}", ("black" if luminance > 0.55 else "white")
            ax2.text(j, i, label, ha="center", va="center", color=color, fontsize=7.5)
    ax2.set_title("(b) Attention U-Net calibration at severity 3", pad=12)
    colorbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    colorbar.set_label("Raw metric value", fontsize=8)
    colorbar.ax.tick_params(labelsize=7.5)
    save(fig, "fig4_radar_heatmap")


# ---------------- Fig 5: uncertainty vs error scatter ----------------
def fig5():
    raw = np.load(RES / "raw_mc.npz")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, name, lab in ((axes[0], "unet", "(a) U-Net"), (axes[1], "attn", "(b) Attention U-Net")):
        u = raw[f"{name}|gaussian_noise_3|sl_unc"]
        e = raw[f"{name}|gaussian_noise_3|sl_err"]
        r = np.corrcoef(u, e)[0, 1]
        ax.scatter(u, e, s=9, alpha=0.55, color=C_ATTN if name == "attn" else C_UNET,
                   edgecolor="none")
        z = np.polyfit(u, e, 1)
        xs = np.linspace(u.min(), u.max(), 50)
        ax.plot(xs, z[0] * xs + z[1], "r--", lw=1.2)
        ax.set_xlabel("Mean predictive entropy")
        ax.set_title(f"{lab}  (r = {r:.2f})", fontsize=8.5)
    axes[0].set_ylabel("Segmentation error (1 - Dice)")
    fig.tight_layout()
    save(fig, "fig5_unc_scatter")


# ---------------- Fig 6: failure detection ROC ----------------
def fig6():
    import metrics as MM
    raw = np.load(RES / "raw_mc.npz")
    # Reserve the right side for the legend so no ROC curve is hidden by text.
    fig, ax = plt.subplots(figsize=(7.0, 3.15))
    conds = [("clean", "Clean", "#229954", ":")] + \
            [(f"{c}_3", s, None, "-") for c, s in zip(CNAMES, SHORT)]
    cmap = plt.cm.tab10
    k = 0
    for cond, lab, col, ls in conds:
        key = f"attn|{cond}"
        u = raw[f"{key}|sl_unc"]
        dd = raw[f"{key}|sl_dice"]
        y = (dd < R["fail_dice"]).astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        fpr, tpr = MM.roc_curve(u, y)
        auc = MM.auroc(u, y)
        color = col if col else cmap(k % 10)
        ax.plot(fpr, tpr, ls=ls or "-", lw=1.3, color=color, label=f"{lab} ({auc:.2f})")
        k += 1
    ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.6)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title("Failure detection ROC (Attention U-Net)")
    fig.subplots_adjust(left=0.09, right=0.72, bottom=0.18, top=0.88)
    save(fig, "fig6_roc")


# ---------------- Fig 7: qualitative MC dropout ----------------
def fig7():
    import torch
    from models import build, enable_mc_dropout
    from metrics import dice
    torch.manual_seed(2024)
    images = d["images"]
    te = np.where(split == 2)[0]
    te_tumor = [i for i in te if labels[i].max() > 0]
    model = build("attn", base=12, p_drop=0.1)
    model.load_state_dict(torch.load(RES / "attn_best.pt", map_location="cpu"))
    # pick slice with tumor and median-ish Dice for a representative example
    cands = []
    model.eval()
    with torch.no_grad():
        for i in te_tumor[:60]:
            x = torch.from_numpy(images[i].astype(np.float32)[None])
            p = model(x).argmax(1)[0].numpy()
            g = labels[i].copy(); g[g == 4] = 3
            dd = dice(p > 0, g > 0)
            if (g > 0).sum() > 150:
                cands.append((i, dd))
    cands.sort(key=lambda t: t[1])
    i0 = cands[len(cands) // 2][0]
    # MC dropout
    enable_mc_dropout(model)
    x = torch.from_numpy(images[i0].astype(np.float32)[None])
    with torch.no_grad():
        P = torch.stack([torch.softmax(model(x), 1) for _ in range(30)])
    model.eval()
    pmean = P.mean(0)[0].numpy()
    ent = -(pmean * np.log(pmean + 1e-12)).sum(0)
    pred = pmean.argmax(0)
    gt = labels[i0].copy(); gt[gt == 4] = 3
    flair = images[i0][3]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
    panels = [(flair, "gray", "(a) T2-FLAIR input"),
              (np.ma.masked_where(gt == 0, gt), "jet", "(b) Ground truth"),
              (np.ma.masked_where(pred == 0, pred), "jet", "(c) Prediction"),
              (ent, "hot", "(d) Predictive uncertainty")]
    for ax, (im, cm, ti) in zip(axes, panels):
        ax.imshow(flair, cmap="gray")
        if ti != "(a) T2-FLAIR input":
            ax.imshow(im, cmap=cm, vmin=0, vmax=3 if cm == "jet" else None,
                      alpha=0.85 if cm == "jet" else 1.0)
        ax.set_title(ti, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig7_qualitative")
    tumor = gt > 0
    boundary = ndimage.binary_dilation(tumor, iterations=2) & ~ndimage.binary_erosion(tumor, iterations=2)
    interior = tumor & ~boundary
    if interior.sum() == 0:
        interior = tumor
    json.dump({"slice": int(i0), "dice": float(dice(pred > 0, gt > 0)),
               "unc_at_boundary": float(ent[boundary].mean()),
               "unc_inside": float(ent[interior].mean())},
              open(RES / "fig7_meta.json", "w"), indent=2)


# ---------------- Fig 8: selective prediction ----------------
def fig8():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for name, col, lab in (("unet", C_UNET, "U-Net"), ("attn", C_ATTN, "Attention U-Net")):
        curve = R["selective"][name]
        cov = [c["coverage"] * 100 for c in curve]
        dd = [c["dice_retained"] for c in curve]
        ax.plot(cov, dd, "o-", ms=3.5, lw=1.3, color=col, label=lab)
    # operating point: 75% coverage for attn
    curve = R["selective"]["attn"]
    cov = np.array([c["coverage"] * 100 for c in curve])
    dd = np.array([c["dice_retained"] for c in curve])
    j = np.argmin(np.abs(np.array(cov) - 75))
    ax.annotate(f"op. point\n({cov[j]:.0f}% cov, Dice {dd[j]:.3f})",
                (cov[j], dd[j]), textcoords="offset points", xytext=(16, 14),
                ha="left", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="0.7", alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.plot(cov[j], dd[j], "k*", ms=9)
    ax.set_xlabel("Coverage (% predictions retained)")
    ax.set_ylabel("Dice on retained predictions")
    ax.invert_xaxis()
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig8_selective")
    return cov[j], dd[j]


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
    print("all figures done")
