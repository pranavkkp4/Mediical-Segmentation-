"""Train U-Net / Attention U-Net on the phantom cohort.

Usage: python3 train.py --name unet
Saves: results/{name}_best.pt, results/{name}_history.json

For a patient-level cross-validation fold, pass --train-patients and
--val-patients as comma-separated IDs, plus --output-dir.
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from models import build, count_params
from paths import DATASET_PATH, RESULTS_DIR, ensure_dirs

torch.set_num_threads(2)
torch.manual_seed(42)
DATA = DATASET_PATH
RES = RESULTS_DIR


def augment(img, lab, rng):
    if rng.random() < 0.5:
        img, lab = img[:, :, ::-1], lab[:, ::-1]
    if rng.random() < 0.5:
        img, lab = img[:, ::-1, :], lab[::-1, :]
    k = rng.integers(0, 4)
    if k:
        img, lab = np.rot90(img, k, axes=(1, 2)), np.rot90(lab, k)
    if rng.random() < 0.5:
        ang = rng.uniform(-15, 15)
        img = np.stack([ndimage.rotate(img[c], ang, reshape=False, order=1,
                                       mode="nearest") for c in range(img.shape[0])])
        lab = ndimage.rotate(lab, ang, reshape=False, order=0, mode="nearest")
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def remap(y):
    y = y.copy()
    y[y == 4] = 3
    return y


def soft_dice_loss(logits, target, eps=1.0):
    prob = torch.softmax(logits, dim=1)
    oh = F.one_hot(target, num_classes=4).permute(0, 3, 1, 2).float()
    loss = 0.0
    for c in range(1, 4):
        p, g = prob[:, c], oh[:, c]
        loss += 1.0 - (2.0 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)
    return loss / 3.0


def val_wt_dice(model, images, labels, idxs, bs=24):
    model.eval()
    ds = []
    with torch.no_grad():
        for i in range(0, len(idxs), bs):
            xb = torch.from_numpy(images[idxs[i:i + bs]].astype(np.float32))
            yb = torch.from_numpy(remap(labels[idxs[i:i + bs]].astype(np.int64)))
            pred = model(xb).argmax(1)
            p, g = (pred > 0).float(), (yb > 0).float()
            inter = (p * g).sum(dim=(1, 2))
            denom = p.sum(dim=(1, 2)) + g.sum(dim=(1, 2))
            d = torch.where(denom > 0, 2 * inter / (denom + 1e-8),
                            (p.sum(dim=(1, 2)) == 0).float())
            ds.extend(d.cpu().numpy().tolist())
    return float(np.mean(ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="unet")
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--subsample", type=float, default=0.62)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-patients", default=None,
                    help="comma-separated patient IDs; overrides dataset split")
    ap.add_argument("--val-patients", default=None,
                    help="comma-separated patient IDs; overrides dataset split")
    ap.add_argument("--output-dir", default=None,
                    help="directory for fold-specific checkpoint and history")
    args = ap.parse_args()

    ensure_dirs()
    out_dir = RES if args.output_dir is None else __import__("pathlib").Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA)
    images, labels, split, patient = d["images"], d["labels"], d["split"], d["patient"]
    tr = np.where(split == 0)[0]
    va = np.where(split == 1)[0]
    if (args.train_patients is None) != (args.val_patients is None):
        raise ValueError("--train-patients and --val-patients must be supplied together")
    if args.train_patients is not None:
        train_patients = np.fromstring(args.train_patients, sep=",", dtype=int)
        val_patients = np.fromstring(args.val_patients, sep=",", dtype=int)
        if len(train_patients) == 0 or len(val_patients) == 0:
            raise ValueError("cross-validation patient lists must be non-empty")
        tr = np.where(np.isin(patient, train_patients))[0]
        va = np.where(np.isin(patient, val_patients))[0]
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = build(args.name, base=args.base, p_drop=args.p_drop)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {"name": args.name, "params": int(n_params), "base": args.base,
            "batch": args.batch, "lr": args.lr, "subsample": args.subsample,
            "n_train_slices": int(len(tr)), "n_val_slices": int(len(va)),
            "hist": []}
    best, best_state, bad = -1.0, None, 0
    t0 = time.time()

    for ep in range(args.epochs):
        model.train()
        idx = rng.choice(tr, int(len(tr) * args.subsample), replace=False)
        ep_loss, nb = 0.0, 0
        for i in range(0, len(idx), args.batch):
            bidx = idx[i:i + args.batch]
            xs, ys = [], []
            for j in bidx:
                x, y = augment(images[j].astype(np.float32), labels[j].copy(), rng)
                xs.append(x)
                ys.append(remap(y.astype(np.int64)))
            xb = torch.from_numpy(np.stack(xs))
            yb = torch.from_numpy(np.stack(ys))
            opt.zero_grad()
            logits = model(xb)
            loss = 0.5 * F.cross_entropy(logits, yb) + 0.5 * soft_dice_loss(logits, yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            nb += 1
        sched.step()
        vd = val_wt_dice(model, images, labels, va, args.batch)
        hist["hist"].append({"epoch": ep, "loss": ep_loss / nb,
                             "val_dice_wt": vd, "lr": sched.get_last_lr()[0]})
        flag = ""
        if vd > best:
            best, best_state, bad = vd, {k: v.clone() for k, v in
                                         model.state_dict().items()}, 0
            flag = " *best*"
            torch.save(best_state, out_dir / f"{args.name}_best.pt")
        else:
            bad += 1
        print(f"[{args.name}] ep {ep + 1}/{args.epochs} loss={ep_loss / nb:.4f} "
              f"valWT={vd:.4f} ({time.time() - t0:.0f}s){flag}", flush=True)
        if bad >= args.patience:
            print(f"[{args.name}] early stop at epoch {ep + 1}", flush=True)
            break

    hist["best_val_dice_wt"] = best
    hist["wall_time_s"] = time.time() - t0
    with open(out_dir / f"{args.name}_history.json", "w") as f:
        json.dump(hist, f, indent=2)
    print(f"[{args.name}] DONE best={best:.4f} params={n_params} "
          f"time={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
