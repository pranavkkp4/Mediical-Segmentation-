"""Fill paper template tokens with real results and emit final.html."""
import json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATASET_PATH, PAPER_DIR, RESULTS_DIR, ensure_dirs

RES = RESULTS_DIR
PAPER = PAPER_DIR

ensure_dirs()
R = json.load(open(RES / "results.json"))
HU = json.load(open(RES / "unet_history.json"))
HA = json.load(open(RES / "attn_history.json"))
F7 = json.load(open(RES / "fig7_meta.json"))
TIM = json.load(open(RES / "timing.json"))
d = __import__("numpy").load(DATASET_PATH)
STATS = json.loads(str(d["stats"]))

CN = ["gaussian_noise", "motion_blur", "defocus_blur", "low_resolution",
      "contrast_shift", "brightness_shift", "occlusion", "jpeg_compression"]
PRETTY = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur",
          "defocus_blur": "Defocus blur", "low_resolution": "Low resolution",
          "contrast_shift": "Contrast shift", "brightness_shift": "Brightness shift",
          "occlusion": "Occlusion", "jpeg_compression": "JPEG compression"}
KEY = {"gaussian_noise": "GAUSS", "motion_blur": "MOTION", "defocus_blur": "DEFOCUS",
       "low_resolution": "LOWRES", "contrast_shift": "CONTRAST",
       "brightness_shift": "BRIGHT", "occlusion": "OCCL", "jpeg_compression": "JPEG"}

clean, sweep, mc, sel = R["clean"], R["sweep"], R["mc"], R["selective"]

def is_finite(x):
    return x is not None and math.isfinite(float(x))


def f3(x):
    return "&ndash;" if not is_finite(x) else f"{float(x):.3f}"


def f4(x): return f"{x:.4f}"
def pct(x): return f"{x:.0f}"

tok = {}
# ---- clean table II ----
for m, pre in (("unet", "U"), ("attn", "A")):
    c = clean[m]
    tok[f"{pre}_ET"] = f4(c["ET_dice"]); tok[f"{pre}_ET_IOU"] = f4(c["ET_iou"])
    tok[f"{pre}_TC"] = f4(c["TC_dice"]); tok[f"{pre}_TC_IOU"] = f4(c["TC_iou"])
    tok[f"{pre}_WT"] = f4(c["WT_dice"]); tok[f"{pre}_WT_IOU"] = f4(c["WT_iou"])
    tok[f"{pre}_HD"] = f"{c['HD95']:.2f}"
tok["U_PARAMS"] = f"{HU['params']/1e6:.2f}"
tok["A_PARAMS"] = f"{HA['params']/1e6:.2f}"
tok["CH"] = "12&rightarrow;24&rightarrow;48&rightarrow;96&rightarrow;192"
et_gain = (clean["attn"]["ET_dice"] - clean["unet"]["ET_dice"]) * 100
wt_gain = (clean["attn"]["WT_dice"] - clean["unet"]["WT_dice"]) * 100
tok["ET_GAIN"] = f"+{et_gain:.2f}" if et_gain >= 0 else f"{et_gain:.2f}"
tok["WT_GAIN"] = f"+{wt_gain:.2f}" if wt_gain >= 0 else f"{wt_gain:.2f}"
tok["HD_GAIN"] = f"{clean['unet']['HD95'] - clean['attn']['HD95']:.2f}"
# abstract versions (3 dp)
tok["A_WT"] = f3(clean["attn"]["WT_dice"])
tok["A_GAUSS5"] = f3(sweep["attn"]["gaussian_noise_5"])

# ---- table III sweep ----
for m, pre in (("unet", "U"), ("attn", "A")):
    for c in CN:
        tok[f"T3_{pre}_{KEY[c]}"] = f3(sweep[m][f"{c}_3"])
# worst/second corruption by attn sev3
order = sorted(CN, key=lambda c: sweep["attn"][f"{c}_3"])
worst, second = order[0], order[1]
tok["WORST_CORR"] = PRETTY[worst]
tok["SECOND_CORR"] = PRETTY[second]
tok["A_WORST_DROP"] = f"{(clean['attn']['WT_dice'] - sweep['attn'][worst + '_3']) / clean['attn']['WT_dice'] * 100:.1f}"
tok["U_WORST_DROP"] = f"{(clean['unet']['WT_dice'] - sweep['unet'][worst + '_3']) / clean['unet']['WT_dice'] * 100:.1f}"
tok["ATTN_WINS"] = str(sum(1 for c in CN if sweep["attn"][f"{c}_3"] > sweep["unet"][f"{c}_3"]))

# ---- table IV gaussian progression ----
for m, pre in (("unet", "U"), ("attn", "A")):
    for s in range(1, 6):
        tok[f"T4_{pre}_{s}"] = f3(sweep[m][f"gaussian_noise_{s}"])

# ---- table V calibration (attn) ----
CONDS = [("CLEAN", "clean")] + [(KEY[c], f"{c}_3") for c in CN]
for tkey, cond in CONDS:
    v = mc[f"attn|{cond}"]
    tok[f"T5_{tkey}_DICE"] = f3(v["dice"])
    tok[f"T5_{tkey}_UCE"] = f3(v["uce"])
    tok[f"T5_{tkey}_ECE"] = f3(v["ece"])
    tok[f"T5_{tkey}_AUC"] = f3(v["fail_auroc"])
    tok[f"T5_{tkey}_R"] = f"{v['unc_err_r']:.2f}"

tok["CLEAN_ATTN_AUROC"] = f3(mc["attn|clean"]["fail_auroc"])
_raw = __import__("numpy").load(RES / "raw_mc.npz")
_cd = _raw["attn|clean|sl_dice"]
tok["CLEAN_MIN_DICE"] = f3(float(_cd.min()))
tok["CLEAN_N_FAIL"] = str(int((_cd < R["fail_dice"]).sum()))
tok["GAUSS3_ATTN_AUROC"] = f3(mc["attn|gaussian_noise_3"]["fail_auroc"])
tok["GAUSS3_ATTN_R"] = f"{mc['attn|gaussian_noise_3']['unc_err_r']:.2f}"
tok["GAUSS3_UNET_R"] = f"{mc['unet|gaussian_noise_3']['unc_err_r']:.2f}"
auc_candidates = [c for c in CN if is_finite(mc[f"attn|{c}_3"]["fail_auroc"])]
best_auc_c = max(auc_candidates, key=lambda c: mc[f"attn|{c}_3"]["fail_auroc"])
tok["BEST_AUROC_CORR"] = PRETTY[best_auc_c]
tok["BEST_AUROC_VAL"] = f3(mc[f"attn|{best_auc_c}_3"]["fail_auroc"])

# ---- selective prediction (attn) ----
curve = sel["attn"]
def nearest(cov_target):
    return min(curve, key=lambda c: abs(c["coverage"] * 100 - cov_target))
op = nearest(75)
tok["OP_COV"] = pct(op["coverage"] * 100)
tok["OP_ROUTE"] = pct(100 - op["coverage"] * 100)
tok["OP_DICE"] = f3(op["dice_retained"])
for i, target in enumerate((88, 75, 58), start=1):
    p = nearest(target)
    tok[f"T6_{i}_COV"] = pct(p["coverage"] * 100)
    tok[f"T6_{i}_DICE"] = f3(p["dice_retained"])
    tok[f"T6_{i}_ROUTE"] = pct(100 - p["coverage"] * 100)

# ---- fig7 ----
tok["FIG7_DICE"] = f3(F7["dice"])
tok["FIG7_RATIO"] = f"{F7['unc_at_boundary'] / max(F7['unc_inside'], 1e-9):.1f}"

# ---- dataset / training / timing ----
tok["VOL_TUMOR_PCT"] = pct(STATS["vol_with_tumor"] / STATS["n_patients"] * 100)
tok["BG_RATIO"] = f"{STATS['mean_bg_ratio']:.2f}"
tok["TRAIN_MIN"] = pct((HU["wall_time_s"] + HA["wall_time_s"]) / 2 / 60)
tok["EPOCHS_U"] = str(len(HU["hist"]))
tok["EPOCHS_A"] = str(len(HA["hist"]))
tok["FWD_MS"] = f"{TIM['fwd_ms']:.0f}"
tok["MC_S"] = f"{TIM['mc_s']:.1f}"
total_h = (HU["wall_time_s"] + HA["wall_time_s"] + R.get("eval_wall_s", 0.0)) / 3600
tok["TOTAL_HOURS"] = f"{total_h:.1f}"

html = open(PAPER / "template.html", encoding="utf-8").read()
missing = sorted(set(re.findall(r"\[\[([A-Z0-9_]+)\]\]", html)) - set(tok))
assert not missing, f"missing tokens: {missing}"
for k, v in tok.items():
    html = html.replace(f"[[{k}]]", str(v))
left = re.findall(r"\[\[[A-Z0-9_]+\]\]", html)
assert not left, f"unreplaced: {left}"
open(PAPER / "final.html", "w", encoding="utf-8").write(html)
print(f"final.html written ({len(html)} chars, {len(tok)} tokens)")
