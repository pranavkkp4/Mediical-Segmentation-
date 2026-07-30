"""MC-dropout ablations for Elsevier revision.

With --execute-training this script retrains Attention U-Net at p={.05,.1,.2,.3}
using the original split, then measures clean Dice and severity-3 Gaussian UCE.
It also evaluates T={5,10,20,30,50} for p=.1, reporting AUROC and measured
wall-clock latency.  No values are written into the manuscript automatically.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from corruptions import apply_corruption
from metrics import auroc, dice, uce
from models import build, enable_mc_dropout
from paths import DATASET_PATH, FIGS_DIR, RESULTS_DIR


P_SWEEP = (0.05, 0.10, 0.20, 0.30)
T_SWEEP = (5, 10, 20, 30, 50)


def remap(y):
    y = y.copy(); y[y == 4] = 3
    return y


def mc(model, x, passes):
    enable_mc_dropout(model)
    with torch.no_grad():
        probs = np.stack([torch.softmax(model(x), 1)[0].numpy() for _ in range(passes)])
    model.eval()
    mean = probs.mean(0)
    entropy = -(mean * np.log(mean + 1e-12)).sum(0) / np.log(mean.shape[0])
    return mean, entropy


def evaluate(model, images, labels, test_idx, passes):
    """Evaluate accuracy/calibration without treating setup work as latency."""
    model.eval()
    clean, slice_dice, slice_unc, errors, uncertainties = [], [], [], [], []
    for index in test_idx:
        image, truth = images[index].astype(np.float32), remap(labels[index].astype(np.int64))
        with torch.no_grad():
            pred = model(torch.from_numpy(image[None])).argmax(1)[0].numpy()
        clean.append(dice(pred > 0, truth > 0))
        noisy = apply_corruption(image, "gaussian_noise", 3, np.random.default_rng(720_000 + int(index)))
        mean, entropy = mc(model, torch.from_numpy(noisy[None]), passes)
        mpred = mean.argmax(0)
        slice_dice.append(dice(mpred > 0, truth > 0)); slice_unc.append(float(entropy.mean()))
        selection = truth > 0
        uncertainties.append(entropy[selection])
        errors.append((mpred[selection] != truth[selection]).astype(float))
    failures = np.asarray(slice_dice) < 0.65
    return {"clean_dice": float(np.mean(clean)), "gaussian_s3_uce": uce(np.concatenate(uncertainties),
                                                                             np.concatenate(errors)),
            "gaussian_s3_auroc": auroc(slice_unc, failures)}


def mc_latency_ms(model, images, test_idx, passes, n_slices=32):
    """Measure MC forward-pass wall time per slice, after a warm-up.

    The timing deliberately excludes corruption generation, Dice computation,
    calibration aggregation, and disk I/O.  Those operations are useful for
    evaluation, but are not part of deployment-time MC inference.
    """
    model.eval()
    chosen = test_idx[:min(n_slices, len(test_idx))]
    inputs = [torch.from_numpy(images[index].astype(np.float32)[None]) for index in chosen]
    if not inputs:
        raise ValueError("no test slices available for latency measurement")
    enable_mc_dropout(model)
    with torch.no_grad():
        for _ in range(2):
            model(inputs[0])
        started = time.perf_counter()
        for item in inputs:
            for _ in range(passes):
                model(item)
        elapsed = time.perf_counter() - started
    model.eval()
    return 1000.0 * elapsed / len(inputs)


def make_figures(payload):
    rows = payload["dropout_rate_sweep"]
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    ax.plot([r["uce"] for r in rows], [r["clean_dice"] for r in rows], "o-", color="#2471a3")
    for row in rows:
        ax.annotate(f"p={row['p']:.2f}", (row["uce"], row["clean_dice"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Uncertainty calibration error (Gaussian severity 3)")
    ax.set_ylabel("Clean whole-tumor Dice")
    ax.set_title("MC-dropout rate ablation")
    fig.tight_layout(); fig.savefig(FIGS_DIR / "fig10_dropout_rate_ablation.pdf")
    fig.savefig(FIGS_DIR / "fig10_dropout_rate_ablation.png", dpi=300); plt.close(fig)

    rows = payload["pass_count_sweep"]
    fig, ax1 = plt.subplots(figsize=(5.0, 3.3)); ax2 = ax1.twinx()
    ax1.plot([r["T"] for r in rows], [r["auroc"] for r in rows], "o-", color="#2471a3", label="AUROC")
    ax2.plot([r["T"] for r in rows], [r["latency_ms"] for r in rows], "s--", color="#c0392b", label="Latency")
    ax1.set_xlabel("MC forward passes (T)"); ax1.set_ylabel("Failure-detection AUROC", color="#2471a3")
    ax2.set_ylabel("Inference time per slice (ms)", color="#c0392b")
    ax1.set_title("MC-dropout pass-count trade-off"); fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig11_pass_count_ablation.pdf")
    fig.savefig(FIGS_DIR / "fig11_pass_count_ablation.png", dpi=300); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-training", action="store_true")
    args = parser.parse_args()
    out = RESULTS_DIR / "elsevier_ablation"; out.mkdir(parents=True, exist_ok=True)
    if not args.execute_training:
        plan = {"dropout_rates": P_SWEEP, "pass_counts": T_SWEEP,
                "metric_conditions": {"dice": "clean", "uce_auroc": "Gaussian noise severity 3"}}
        (out / "ablation_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print("wrote ablation plan; add --execute-training to generate measurements")
        return
    data = np.load(DATASET_PATH)
    # Use tumour-bearing slices for calibration and failure detection; retain
    # all slices for the clean Dice reported by ``evaluate``.
    test_idx = np.where(data["split"] == 2)[0]
    rows = []
    script = Path(__file__).with_name("train.py")
    for p in P_SWEEP:
        p_dir = out / f"p_{p:.2f}"; p_dir.mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(script), "--name", "attn", "--p-drop", str(p),
                        "--output-dir", str(p_dir)], check=True)
        model = build("attn", base=12, p_drop=p)
        model.load_state_dict(torch.load(p_dir / "attn_best.pt", map_location="cpu"))
        metrics = evaluate(model, data["images"], data["labels"], test_idx, 30)
        rows.append({"p": p, "clean_dice": metrics["clean_dice"], "uce": metrics["gaussian_s3_uce"]})
    base_model = build("attn", base=12, p_drop=0.10)
    base_model.load_state_dict(torch.load(out / "p_0.10" / "attn_best.pt", map_location="cpu"))
    pass_rows = []
    for passes in T_SWEEP:
        metrics = evaluate(base_model, data["images"], data["labels"], test_idx, passes)
        pass_rows.append({"T": passes, "auroc": metrics["gaussian_s3_auroc"],
                          "latency_ms": mc_latency_ms(base_model, data["images"], test_idx, passes)})
    payload = {"dropout_rate_sweep": rows, "pass_count_sweep": pass_rows}
    (out / "ablation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_figures(payload)
    print(f"wrote {out / 'ablation_results.json'}")


if __name__ == "__main__":
    main()
