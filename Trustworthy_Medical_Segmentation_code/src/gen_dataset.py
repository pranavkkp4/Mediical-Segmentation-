"""Generate the phantom cohort and extract 2D axial slices.

Produces data/dataset.npz with:
    images : (N, 4, 128, 128) float16  (z-scored per volume/modality)
    labels : (N, 128, 128) uint8       (BraTS convention 0/1/2/4)
    patient: (N,) int32                patient id
    split  : (N,) uint8                0=train, 1=val, 2=test
    stats  : JSON dict with cohort statistics
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from phantom import synthesize_volume, zscore_normalize
from paths import DATASET_PATH, ensure_parent

OUT = DATASET_PATH
N_PATIENTS = 60
SLICES_PER_VOL = 40
RNG = np.random.default_rng(1234)

pids = np.arange(N_PATIENTS)
RNG.shuffle(pids)
split_of = {int(p): (0 if i < 42 else 1 if i < 50 else 2) for i, p in enumerate(pids)}

imgs, labs, pats, spls = [], [], [], []
vol_has_tumor = []
t0 = time.time()
for p in range(N_PATIENTS):
    has_tumor = RNG.random() < 0.85
    vol = synthesize_volume(seed=10_000 + p, has_tumor=has_tumor)
    vol = zscore_normalize(vol)
    vol_has_tumor.append(bool(has_tumor and vol["label"].max() > 0))
    lab = vol["label"]
    tumor_z = np.where((lab > 0).sum(axis=(1, 2)) > 15)[0]
    healthy_z = np.where(((lab == 0).all(axis=(1, 2))) &
                         (vol["tissue"].sum(axis=(1, 2)) > 2000))[0]
    n_t = min(len(tumor_z), int(SLICES_PER_VOL * 0.8))
    n_h = min(len(healthy_z), SLICES_PER_VOL - n_t)
    sel = list(RNG.choice(tumor_z, n_t, replace=False)) if n_t else []
    sel += list(RNG.choice(healthy_z, n_h, replace=False)) if n_h else []
    for z in sel:
        img = np.stack([vol[m][z] for m in ("T1", "T1Gd", "T2", "FLAIR")])
        imgs.append(img.astype(np.float16))
        labs.append(lab[z])
        pats.append(p)
        spls.append(split_of[p])
    if (p + 1) % 10 == 0:
        print(f"  {p+1}/{N_PATIENTS} volumes ({time.time()-t0:.0f}s)", flush=True)

images = np.stack(imgs)
labels = np.stack(labs).astype(np.uint8)
patient = np.array(pats, dtype=np.int32)
split = np.array(spls, dtype=np.uint8)
stats = {
    "n_patients": N_PATIENTS,
    "n_slices": int(len(images)),
    "n_train": int((split == 0).sum()),
    "n_val": int((split == 1).sum()),
    "n_test": int((split == 2).sum()),
    "vol_with_tumor": int(sum(vol_has_tumor)),
    "frac_slices_with_tumor": float((labels.reshape(len(labels), -1).max(axis=1) > 0).mean()),
    "mean_bg_ratio": float((labels == 0).mean()),
    "class_pixel_frac": {str(k): float((labels == k).mean()) for k in (0, 1, 2, 4)},
}
ensure_parent(OUT)
np.savez_compressed(OUT, images=images, labels=labels, patient=patient,
                    split=split, stats=json.dumps(stats))
print(json.dumps(stats, indent=2))
print(f"saved {OUT} ({os.path.getsize(OUT)/1e6:.0f} MB) in {time.time()-t0:.0f}s")
