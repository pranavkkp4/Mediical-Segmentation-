"""Patient-level 5-fold CV, paired tests, and 2D third-baseline evaluation.

Default invocation only writes a reproducible fold manifest.  Add
--execute-training to train U-Net, Attention U-Net, and ResUNet and produce
results/elsevier_cv/cv_results.json.  Each outer test fold contains 12 of the
60 volumes.  Five volumes from the remaining 48 form an inner validation set
for early stopping; no test volume is used for model selection.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from corruptions import apply_corruption
from metrics import auroc, dice, hd95, uce
from models import build, enable_mc_dropout
from paths import DATASET_PATH, RESULTS_DIR


MODELS = ("unet", "attn", "resunet")
CORRUPTIONS = ("gaussian_noise", "motion_blur", "defocus_blur",
               "low_resolution", "contrast_shift", "brightness_shift",
               "occlusion", "jpeg_compression")


def remap(labels):
    labels = labels.copy()
    labels[labels == 4] = 3
    return labels


def patient_folds(patient, labels, n_folds=5, seed=2026):
    """Create deterministic, tumor-stratified outer folds at patient level."""
    rng = np.random.default_rng(seed)
    ids = np.unique(patient)
    has_tumor = {int(pid): bool(labels[patient == pid].max() > 0) for pid in ids}
    folds = [[] for _ in range(n_folds)]
    tumor_ids = np.array([p for p in ids if has_tumor[int(p)]], dtype=int)
    healthy_ids = np.array([p for p in ids if not has_tumor[int(p)]], dtype=int)
    rng.shuffle(tumor_ids)
    for i, pid in enumerate(tumor_ids):
        folds[i % n_folds].append(int(pid))
    # Allocate healthy volumes to the currently smallest folds.  This preserves
    # the tumor stratification while guaranteeing 12 outer-test volumes/fold.
    rng.shuffle(healthy_ids)
    for pid in healthy_ids:
        smallest = min(range(n_folds), key=lambda index: (len(folds[index]), index))
        folds[smallest].append(int(pid))
    if any(len(fold) != len(ids) // n_folds for fold in folds):
        raise RuntimeError("could not construct equally sized outer folds")
    return [sorted(fold) for fold in folds]


def fold_manifest(patient, labels, seed):
    folds = patient_folds(patient, labels, seed=seed)
    rng = np.random.default_rng(seed + 1)
    all_ids = set(map(int, np.unique(patient)))
    manifest = []
    for fold, test_ids in enumerate(folds):
        train_pool = sorted(all_ids - set(test_ids))
        # Inner validation remains patient-disjoint and is used only for
        # early stopping; outer test membership is never inspected in training.
        rng_fold = np.random.default_rng(int(rng.integers(2**31 - 1)))
        val_ids = sorted(rng_fold.choice(train_pool, size=5, replace=False).tolist())
        train_ids = sorted(set(train_pool) - set(val_ids))
        manifest.append({"fold": fold + 1, "train_patients": train_ids,
                         "val_patients": val_ids, "test_patients": test_ids})
    return manifest


def corruption_rng(name, patient_id, slice_id):
    seed = 710_000 + (CORRUPTIONS.index(name) + 1) * 100_000
    return np.random.default_rng(seed + int(patient_id) * 100 + int(slice_id))


def mc_probs(model, x, passes):
    enable_mc_dropout(model)
    with torch.no_grad():
        probs = np.stack([torch.softmax(model(x), 1)[0].numpy() for _ in range(passes)])
    model.eval()
    mean = probs.mean(axis=0)
    entropy = -(mean * np.log(mean + 1e-12)).sum(axis=0) / np.log(mean.shape[0])
    return mean, entropy


def evaluate_fold(model, images, labels, patient, test_idx, mc_passes):
    """Metrics required for CV: clean Dice/HD95 and S3 Gaussian UCE/AUROC.

    Corruption Dice is also saved for every severity-3 degradation, enabling
    the requested paired clean-versus-corrupted significance analysis.
    """
    clean_dice, clean_hd = [], []
    per_corruption = {name: [] for name in CORRUPTIONS}
    # Inferential tests use one matched observation per held-out volume, not
    # 40 correlated observations from adjacent slices of the same volume.
    volume_clean = {}
    volume_corruption = {name: {} for name in CORRUPTIONS}
    g_dice, g_unc, voxel_unc, voxel_err = [], [], [], []
    model.eval()
    for index in test_idx:
        image = images[index].astype(np.float32)
        truth = remap(labels[index].astype(np.int64))
        with torch.no_grad():
            pred = torch.softmax(model(torch.from_numpy(image[None])), 1).argmax(1)[0].numpy()
        clean_dice.append(dice(pred > 0, truth > 0))
        clean_hd.append(hd95(pred > 0, truth > 0))
        volume_clean.setdefault(int(patient[index]), []).append(clean_dice[-1])
        for name in CORRUPTIONS:
            img = apply_corruption(image, name, 3, corruption_rng(name, patient[index], index))
            with torch.no_grad():
                cpred = torch.softmax(model(torch.from_numpy(img[None])), 1).argmax(1)[0].numpy()
            value = dice(cpred > 0, truth > 0)
            per_corruption[name].append(value)
            volume_corruption[name].setdefault(int(patient[index]), []).append(value)

        gaussian = apply_corruption(image, "gaussian_noise", 3,
                                    corruption_rng("gaussian_noise", patient[index], index))
        mean, entropy = mc_probs(model, torch.from_numpy(gaussian[None]), mc_passes)
        mpred = mean.argmax(axis=0)
        g_dice.append(dice(mpred > 0, truth > 0))
        g_unc.append(float(entropy.mean()))
        # Evaluate calibration in the tumor neighbourhood, matching the
        # original protocol while retaining a deterministic sample cap.
        selection = (truth > 0).ravel()
        selected = np.flatnonzero(selection)
        if len(selected):
            selected = selected[:min(2_000, len(selected))]
            voxel_unc.append(entropy.ravel()[selected])
            voxel_err.append((mpred.ravel()[selected] != truth.ravel()[selected]).astype(float))

    failures = np.asarray(g_dice) < 0.65
    fold_uce = (uce(np.concatenate(voxel_unc), np.concatenate(voxel_err))
                if voxel_unc else None)
    fold_auroc = auroc(g_unc, failures)
    return {
        "clean_dice": clean_dice,
        "clean_hd95": clean_hd,
        "corruption_dice": per_corruption,
        "gaussian_s3_uce": fold_uce,
        "gaussian_s3_auroc": None if not np.isfinite(fold_auroc) else fold_auroc,
        "gaussian_s3_dice": g_dice,
        "volume_dice": {
            "clean": {str(pid): float(np.mean(values)) for pid, values in volume_clean.items()},
            "corruptions": {
                name: {str(pid): float(np.mean(values)) for pid, values in values_by_patient.items()}
                for name, values_by_patient in volume_corruption.items()
            },
        },
    }


def mean_sd(values):
    values = np.asarray([np.nan if value is None else value for value in values], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": None, "std": None}
    return {"mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def summarise(raw):
    summary = {}
    for model in MODELS:
        rows = raw[model]
        summary[model] = {
            "clean_dice": mean_sd([np.mean(row["clean_dice"]) for row in rows]),
            "hd95": mean_sd([np.nanmean(row["clean_hd95"]) for row in rows]),
            "uce": mean_sd([row["gaussian_s3_uce"] for row in rows]),
            "auroc": mean_sd([row["gaussian_s3_auroc"] for row in rows]),
            "severity3_dice": {name: mean_sd([np.mean(row["corruption_dice"][name])
                                                for row in rows]) for name in CORRUPTIONS},
        }
    p_values = {}
    for condition in ("clean", *CORRUPTIONS):
        u, a = [], []
        for fu, fa in zip(raw["unet"], raw["attn"]):
            u_by_volume = (fu["volume_dice"]["clean"] if condition == "clean" else
                           fu["volume_dice"]["corruptions"][condition])
            a_by_volume = (fa["volume_dice"]["clean"] if condition == "clean" else
                           fa["volume_dice"]["corruptions"][condition])
            matched = sorted(set(u_by_volume) & set(a_by_volume), key=int)
            u.extend(u_by_volume[pid] for pid in matched)
            a.extend(a_by_volume[pid] for pid in matched)
        delta = np.asarray(a) - np.asarray(u)
        try:
            p_value = float(wilcoxon(delta, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_value = None
        p_values[condition] = {"test": "paired Wilcoxon signed-rank",
                               "n_volumes": len(delta), "attention_minus_unet": float(delta.mean()),
                               "p_value": p_value}
    return summary, p_values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--execute-training", action="store_true")
    args = parser.parse_args()
    data = np.load(DATASET_PATH)
    images, labels, patient = data["images"], data["labels"], data["patient"]
    out = RESULTS_DIR / "elsevier_cv"
    out.mkdir(parents=True, exist_ok=True)
    manifest = fold_manifest(patient, labels, args.seed)
    (out / "fold_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out / 'fold_manifest.json'}")
    if not args.execute_training:
        print("Dry run only. Add --execute-training to run all 15 training jobs and CV evaluation.")
        return

    raw = {name: [] for name in MODELS}
    for fold in manifest:
        fold_dir = out / f"fold_{fold['fold']}"
        fold_dir.mkdir(exist_ok=True)
        train_ids = ",".join(map(str, fold["train_patients"]))
        val_ids = ",".join(map(str, fold["val_patients"]))
        test_idx = np.where(np.isin(patient, fold["test_patients"]))[0]
        for model_name in MODELS:
            command = [sys.executable, str(Path(__file__).with_name("train.py")),
                       "--name", model_name, "--output-dir", str(fold_dir),
                       "--train-patients", train_ids, "--val-patients", val_ids,
                       "--seed", str(args.seed + fold["fold"])]
            subprocess.run(command, check=True)
            model = build(model_name, base=12, p_drop=0.1)
            model.load_state_dict(torch.load(fold_dir / f"{model_name}_best.pt", map_location="cpu"))
            raw[model_name].append(evaluate_fold(model, images, labels, patient, test_idx,
                                                 args.mc_passes))
    summary, p_values = summarise(raw)
    payload = {"protocol": {"outer_folds": 5, "patient_level": True,
                            "mc_passes": args.mc_passes,
                            "corruption_metrics": "severity-3"},
               "summary": summary, "paired_tests": p_values, "fold_results": raw}
    (out / "cv_results.json").write_text(json.dumps(json_ready(payload), indent=2,
                                                     allow_nan=False), encoding="utf-8")
    print(f"wrote {out / 'cv_results.json'}")


if __name__ == "__main__":
    main()
