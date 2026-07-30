"""Full evaluation: clean performance, corruption robustness, MC dropout
uncertainty, calibration, failure detection, selective prediction.

Run after train.py. Saves results/results.json and results/raw_*.npz.
All computation in model label space {0=bg,1=NCR/NET,2=ED,3=ET}.
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from models import build, enable_mc_dropout
from corruptions import NAMES, SEVERITIES, apply_corruption
import metrics as M
from paths import DATASET_PATH, RESULTS_DIR, ensure_dirs

torch.set_num_threads(2)
torch.manual_seed(12345)
RES = RESULTS_DIR
DATA = DATASET_PATH
T_MC = 30          # stochastic forward passes
N_MC_SLICES = 120  # tumor-bearing test slices for MC dropout analysis
FAIL_DICE = 0.65   # slice-level failure threshold (WT Dice)

ensure_dirs()
d = np.load(DATA)
images, labels, split = d["images"], d["labels"], d["split"]
te = np.where(split == 2)[0]
te_tumor = np.array([i for i in te if labels[i].max() > 0])
print(f"test slices: {len(te)}, tumor-bearing: {len(te_tumor)}", flush=True)

MODELS = {}


def load_models(names, p_drop=0.1):
    """Load an explicit model set; defaults preserve the original study."""
    loaded = {}
    for name in names:
        m = build(name, base=12, p_drop=p_drop)
        m.load_state_dict(torch.load(RES / f"{name}_best.pt", map_location="cpu"))
        m.eval()
        loaded[name] = m
    return loaded

results = {"n_test": int(len(te)), "n_test_tumor": int(len(te_tumor)),
           "T_mc": T_MC, "fail_dice": FAIL_DICE}


def remap(y):
    y = y.copy()
    y[y == 4] = 3
    return y


def region_masks(p, g):
    """Return dict region -> (pred_mask, gt_mask) in model label space."""
    return {
        "ET": (p == 3, g == 3),
        "TC": ((p == 1) | (p == 3), (g == 1) | (g == 3)),
        "WT": (p > 0, g > 0),
    }


def forward_probs(model, x):
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)


def corruption_rng(cname, severity, slice_idx):
    """Stable RNG so each model sees the same corrupted slice."""
    cid = NAMES.index(cname) + 1
    seed = 999_000 + cid * 100_000 + int(severity) * 10_000 + int(slice_idx)
    return np.random.default_rng(seed)


def eval_clean():
    """Table II: clean test performance per model."""
    out = {}
    for name, model in MODELS.items():
        rows = {"ET": [], "TC": [], "WT": []}
        iou_r = {"ET": [], "TC": [], "WT": []}
        hd, bd = [], []
        for i in te:
            x = torch.from_numpy(images[i].astype(np.float32)[None])
            g = remap(labels[i].astype(np.int64))
            p = forward_probs(model, x).argmax(1)[0].numpy()
            for reg, (pm, gm) in region_masks(p, g).items():
                rows[reg].append(M.dice(pm, gm))
                iou_r[reg].append(M.iou(pm, gm))
            pm, gm = p > 0, g > 0
            if pm.sum() and gm.sum():
                hd.append(M.hd95(pm, gm))
            bd.append(M.boundary_dice(pm, gm))
        out[name] = {
            "ET_dice": float(np.mean(rows["ET"])), "ET_iou": float(np.mean(iou_r["ET"])),
            "TC_dice": float(np.mean(rows["TC"])), "TC_iou": float(np.mean(iou_r["TC"])),
            "WT_dice": float(np.mean(rows["WT"])), "WT_iou": float(np.mean(iou_r["WT"])),
            "HD95": float(np.nanmean(hd)), "boundary_dice": float(np.mean(bd)),
        }
        print(f"[clean] {name}: WT={out[name]['WT_dice']:.4f} "
              f"TC={out[name]['TC_dice']:.4f} ET={out[name]['ET_dice']:.4f} "
              f"HD95={out[name]['HD95']:.2f}px", flush=True)
    return out


def eval_corruption_sweep():
    """WT Dice for every corruption x severity (deterministic forward)."""
    sweep = {name: {"clean": None} for name in MODELS}
    for cname in NAMES:
        for sev in SEVERITIES:
            for mname, model in MODELS.items():
                ds = []
                for i in te:
                    xc = apply_corruption(images[i].astype(np.float32), cname, sev,
                                          corruption_rng(cname, sev, i))
                    x = torch.from_numpy(xc[None])
                    g = remap(labels[i].astype(np.int64))
                    p = forward_probs(model, x).argmax(1)[0].numpy()
                    ds.append(M.dice(p > 0, g > 0))
                sweep[mname][f"{cname}_{sev}"] = float(np.mean(ds))
            print(f"[sweep] {cname} sev{sev} done ({time.strftime('%H:%M:%S')})",
                  flush=True)
    return sweep


def mc_dropout_slice(model, x, T):
    """Return predictive mean probs (H,W,C), entropy, mutual information."""
    enable_mc_dropout(model)
    probs = []
    with torch.no_grad():
        for _ in range(T):
            probs.append(torch.softmax(model(x), dim=1)[0].numpy())
    model.eval()
    P = np.stack(probs)                       # (T,C,H,W)
    pmean = P.mean(axis=0)                    # (C,H,W)
    ent = -(pmean * np.log(pmean + 1e-12)).sum(axis=0)          # (H,W)
    ent_t = -(P * np.log(P + 1e-12)).sum(axis=1).mean(axis=0)   # (H,W)
    mi = ent - ent_t
    ent = ent / np.log(pmean.shape[0])        # normalise to [0, 1]
    return pmean, ent.astype(np.float32), mi.astype(np.float32)


def eval_mc(condition_list):
    """MC dropout analysis for given conditions. condition: ('clean',0) or
    (cname, sev)."""
    mc_idx = te_tumor[:N_MC_SLICES]
    out = {}
    raw = {}
    for cname, sev in condition_list:
        cond = "clean" if cname == "clean" else f"{cname}_{sev}"
        for mname, model in MODELS.items():
            sl_dice, sl_unc, sl_err = [], [], []
            v_unc, v_err, v_conf, v_cor = [], [], [], []
            t0 = time.time()
            for i in mc_idx:
                img = images[i].astype(np.float32)
                if cname != "clean":
                    img = apply_corruption(img, cname, sev, corruption_rng(cname, sev, i))
                x = torch.from_numpy(img[None])
                g = remap(labels[i].astype(np.int64))
                pmean, ent, mi = mc_dropout_slice(model, x, T_MC)
                p = pmean.argmax(axis=0)
                dd = M.dice(p > 0, g > 0)
                sl_dice.append(dd)
                sl_unc.append(float(ent.mean()))
                sl_err.append(1.0 - dd)
                # voxel-level (subsample for memory): tumor neighborhood
                gm = g > 0
                band = gm | (np.abs(np.gradient(g.astype(float))[0]) > 0)
                sel = np.random.default_rng(i).choice(
                    np.where(band.ravel())[0],
                    min(2000, band.sum()), replace=False)
                pf = pmean.transpose(1, 2, 0).reshape(-1, 4)[sel]
                ef = ent.ravel()[sel]
                gf = g.ravel()[sel]
                pr = pf.argmax(axis=1)
                v_unc.append(ef)
                v_err.append((pr != gf).astype(float))
                v_conf.append(pf.max(axis=1))
                v_cor.append((pr == gf).astype(float))
            u = np.concatenate(v_unc); e = np.concatenate(v_err)
            cf = np.concatenate(v_conf); cr = np.concatenate(v_cor)
            key = f"{mname}|{cond}"
            out[key] = {
                "dice": float(np.mean(sl_dice)),
                "uce": M.uce(u, e),
                "ece": M.ece(cf, cr),
                "fail_auroc": M.auroc(sl_unc, [1 if dd < FAIL_DICE else 0
                                               for dd in sl_dice]),
                "unc_err_r": M.pearson(sl_unc, sl_err),
                "mean_unc": float(np.mean(sl_unc)),
            }
            raw[key] = {"sl_dice": np.array(sl_dice), "sl_unc": np.array(sl_unc),
                        "sl_err": np.array(sl_err)}
            print(f"[mc] {key}: dice={out[key]['dice']:.4f} "
                  f"auroc={out[key]['fail_auroc']:.3f} r={out[key]['unc_err_r']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return out, raw


def eval_selective():
    """Risk-coverage on clean test data (all test slices, MC T=30)."""
    out = {}
    for mname, model in MODELS.items():
        sl_unc, sl_dice = [], []
        for i in te:
            x = torch.from_numpy(images[i].astype(np.float32)[None])
            g = remap(labels[i].astype(np.int64))
            pmean, ent, mi = mc_dropout_slice(model, x, T_MC)
            p = pmean.argmax(axis=0)
            sl_dice.append(M.dice(p > 0, g > 0))
            sl_unc.append(float(ent.mean()))
        sl_unc = np.array(sl_unc); sl_dice = np.array(sl_dice)
        curve = []
        for tau_frac in np.linspace(0.0, 1.0, 21):
            thr = np.quantile(sl_unc, tau_frac)
            keep = sl_unc <= thr
            cov = keep.mean()
            rd = sl_dice[keep].mean() if keep.sum() else np.nan
            curve.append({"q": float(tau_frac), "coverage": float(cov),
                          "dice_retained": float(rd)})
        out[mname] = {"curve": curve, "sl_unc": sl_unc.tolist(),
                      "sl_dice": sl_dice.tolist()}
        print(f"[selective] {mname} done", flush=True)
    return out


def checkpoint():
    def json_ready(value):
        if isinstance(value, dict):
            return {k: json_ready(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_ready(v) for v in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            value = float(value)
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    with open(RES / "results.json", "w") as f:
        json.dump(json_ready(results), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="unet,attn",
                        help="comma-separated checkpoint names, e.g. unet,attn,resunet")
    parser.add_argument("--p-drop", type=float, default=0.1)
    args = parser.parse_args()
    model_names = tuple(name.strip() for name in args.models.split(",") if name.strip())
    if not model_names:
        raise ValueError("--models must include at least one model")
    MODELS = load_models(model_names, args.p_drop)
    results["models"] = list(model_names)
    t0 = time.time()
    results["clean"] = eval_clean()
    checkpoint()
    results["sweep"] = eval_corruption_sweep()
    checkpoint()
    conds = [("clean", 0)] + [(c, 3) for c in NAMES]
    mc_out, mc_raw = {}, {}
    for cond in conds:
        o, r = eval_mc([cond])
        mc_out.update(o)
        mc_raw.update(r)
        results["mc"] = mc_out
        checkpoint()
    np.savez(RES / "raw_mc.npz",
             **{f"{k}|{f}": v[f] for k, v in mc_raw.items() for f in v})
    results["selective"] = {k: v["curve"] for k, v in eval_selective().items()}
    checkpoint()
    results["eval_wall_s"] = time.time() - t0
    checkpoint()
    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min", flush=True)
