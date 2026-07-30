"""
Biophysical phantom generator for BraTS-style multimodal brain tumor MRI.

Generates synthetic 3D head volumes with four MRI modalities (T1, T1Gd, T2,
FLAIR) and BraTS-convention tumor sub-region labels:
    1 = NCR/NET (necrotic / non-enhancing tumor core)
    2 = ED      (peritumoral edema)
    4 = ET      (gadolinium-enhancing tumor)

The simulator follows the BrainWeb / Shepp-Logan phantom tradition: tissue
probability maps are perturbed by smooth Gaussian random fields, tumor
compartments are modelled as noise-deformed nested blobs with an infiltrative
edema front, and modality contrast is imposed from tissue-specific intensity
priors with additive texture, a multiplicative low-frequency bias field, and
Gaussian acquisition noise.
"""
import numpy as np
from scipy import ndimage

# tissue ids
BG, SKULL, WM, GM, CSF = 0, 1, 2, 3, 4
# label ids (BraTS convention)
L_NCR, L_ED, L_ET = 1, 2, 4


def _grf(shape, sigma, rng):
    """Gaussian random field: smoothed white noise, normalised to [0, 1]."""
    field = rng.standard_normal(shape)
    field = ndimage.gaussian_filter(field, sigma, mode="reflect")
    field -= field.min()
    field /= (field.max() + 1e-8)
    return field


def _deform(labels, rng, strength=2.5, smooth=6.0):
    """Smooth random elastic deformation of a nearest-neighbour label map."""
    shape = labels.shape
    dx = ndimage.gaussian_filter(rng.standard_normal(shape), smooth) * strength
    dy = ndimage.gaussian_filter(rng.standard_normal(shape), smooth) * strength
    dz = ndimage.gaussian_filter(rng.standard_normal(shape), smooth) * strength
    zz, yy, xx = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]),
                             np.arange(shape[2]), indexing="ij")
    coords = [np.clip(zz + dz, 0, shape[0] - 1),
              np.clip(yy + dy, 0, shape[1] - 1),
              np.clip(xx + dx, 0, shape[2] - 1)]
    return ndimage.map_coordinates(labels, coords, order=0, mode="constant", cval=BG)


def make_tissue_map(rng, shape=(64, 128, 128)):
    """Build a deformed 3D tissue label map (BG/SKULL/WM/GM/CSF)."""
    z, y, x = shape
    cz, cy, cx = z / 2.0, y / 2.0 + rng.uniform(-3, 3), x / 2.0 + rng.uniform(-3, 3)
    ry = rng.uniform(42, 49)          # axial radii
    rx = ry * rng.uniform(0.80, 0.90)
    rz = z * rng.uniform(0.62, 0.78)  # superior-inferior extent
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(y), np.arange(x), indexing="ij")
    ell = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2

    brain = ell <= 1.0
    skull = (ell <= 1.22) & ~brain

    # WM/GM interface driven by a Gaussian random field
    g1 = _grf(shape, sigma=rng.uniform(4.5, 6.5), rng=rng)
    core = ell < (0.42 + 0.18 * (g1 - 0.5))
    wm = brain & core
    gm = brain & ~core

    # ventricles: paired central CSF blobs + cortical sulci
    g2 = _grf(shape, sigma=3.0, rng=rng)
    vent = (((yy - cy) / (ry * 0.34)) ** 2 + ((xx - cx) / (rx * 0.42)) ** 2
            + ((zz - cz) / (rz * 0.55)) ** 2) < (0.55 + 0.45 * (g2 - 0.5))
    csf = brain & vent & (ell < 0.30)
    wm &= ~csf
    gm &= ~csf
    # sulci: thin CSF creases near the cortical rim
    g3 = _grf(shape, sigma=2.0, rng=rng)
    sulci = brain & (ell > 0.78) & (g3 > 0.80)
    gm &= ~sulci
    csf |= sulci

    tissue = np.full(shape, BG, dtype=np.uint8)
    tissue[skull] = SKULL
    tissue[wm] = WM
    tissue[gm] = GM
    tissue[csf] = CSF
    return _deform(tissue, rng)


def make_tumor(tissue, rng, has_tumor=True):
    """Place nested tumor compartments; returns (label_map, tumor_masks)."""
    labels = np.zeros(tissue.shape, dtype=np.uint8)
    masks = {"edema": np.zeros_like(labels, bool),
             "et": np.zeros_like(labels, bool),
             "ncr": np.zeros_like(labels, bool)}
    if not has_tumor:
        return labels, masks

    brain = (tissue == WM) | (tissue == GM)
    if not brain.any():
        return labels, masks
    # random tumor centre inside the brain, away from the rim
    cy = rng.integers(30, 98)
    cx = rng.integers(30, 98)
    cz = rng.integers(16, 48)
    for _ in range(50):
        if brain[cz, cy, cx]:
            break
        cy = rng.integers(30, 98)
        cx = rng.integers(30, 98)
        cz = rng.integers(16, 48)
    z, y, x = tissue.shape
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(y), np.arange(x), indexing="ij")

    # infiltrative edema: noise-modulated ellipsoid front
    r_ed = rng.uniform(13, 21)
    a = rng.uniform(0.75, 1.25)
    front = _grf(tissue.shape, sigma=rng.uniform(2.5, 4.0), rng=rng)
    d = np.sqrt(((yy - cy) / (r_ed * a)) ** 2 + ((xx - cx) / (r_ed / a)) ** 2
                + ((zz - cz) / (r_ed * 0.9)) ** 2)
    edema = (d < (0.75 + 0.55 * (front - 0.5))) & brain
    # edema respects CSF boundaries
    edema &= (tissue != CSF)

    # enhancing rim: shell around the core
    r_core = r_ed * rng.uniform(0.38, 0.52)
    g_core = _grf(tissue.shape, sigma=2.0, rng=rng)
    dc = np.sqrt(((yy - cy) / (r_core * a)) ** 2 + ((xx - cx) / (r_core / a)) ** 2
                 + ((zz - cz) / (r_core * 0.9)) ** 2)
    core_region = (dc < (0.8 + 0.4 * (g_core - 0.5)))
    rim_outer = ndimage.binary_dilation(core_region, iterations=int(rng.uniform(2, 4)))
    et = rim_outer & ~core_region & edema

    # necrotic core: irregular interior
    ncr = core_region & edema & ~et
    # occasionally a non-enhancing satellite nodule
    if rng.random() < 0.35:
        sy, sx, sz = cy + rng.integers(-14, 14), cx + rng.integers(-14, 14), cz + rng.integers(-6, 6)
        sr = rng.uniform(2.5, 4.5)
        sat = ((yy - sy) ** 2 + (xx - sx) ** 2 + ((zz - sz) * 1.4) ** 2) < sr ** 2
        ncr |= sat & edema & ~et

    masks = {"edema": edema, "et": et, "ncr": ncr}
    labels[edema] = L_ED
    labels[ncr] = L_NCR
    labels[et] = L_ET
    return labels, masks


# modality intensity priors: mean intensity in [0, 1] per tissue/compartment
CONTRAST = {
    "T1":   {BG: 0.02, SKULL: 0.35, WM: 0.85, GM: 0.62, CSF: 0.14,
             "edema": 0.50, "et": 0.68, "ncr": 0.26},
    "T1Gd": {BG: 0.02, SKULL: 0.33, WM: 0.78, GM: 0.60, CSF: 0.12,
             "edema": 0.50, "et": 0.98, "ncr": 0.28},
    "T2":   {BG: 0.02, SKULL: 0.22, WM: 0.45, GM: 0.66, CSF: 0.98,
             "edema": 0.90, "et": 0.72, "ncr": 0.58},
    "FLAIR": {BG: 0.02, SKULL: 0.24, WM: 0.38, GM: 0.58, CSF: 0.06,
              "edema": 0.94, "et": 0.70, "ncr": 0.50},
}


def synthesize_volume(seed, has_tumor=None, shape=(64, 128, 128)):
    """Generate one patient volume.

    Returns dict with keys 'T1','T1Gd','T2','FLAIR' (float32, raw contrast),
    'label' (uint8 BraTS-convention), 'tissue' (uint8).
    """
    rng = np.random.default_rng(seed)
    if has_tumor is None:
        has_tumor = rng.random() < 0.85
    tissue = make_tissue_map(rng, shape)
    labels, masks = make_tumor(tissue, rng, has_tumor)

    vol = {}
    bias = 0.90 + 0.25 * _grf(shape, sigma=9.0, rng=rng)          # bias field
    contrast_jit = rng.uniform(0.88, 1.12)   # scanner/protocol variation
    snr = rng.uniform(0.85, 1.3)             # per-acquisition SNR
    for mod, priors in CONTRAST.items():
        img = np.zeros(shape, dtype=np.float32)
        for tid, mu in priors.items():
            if isinstance(tid, int):
                img[tissue == tid] = mu * rng.uniform(0.95, 1.05) * contrast_jit
        for comp, mu in priors.items():
            if isinstance(comp, str):
                img[masks[comp]] = mu * rng.uniform(0.92, 1.08) * contrast_jit
        # coherent tissue texture + voxel noise
        img += 0.06 * (_grf(shape, sigma=1.5, rng=rng) - 0.5)
        img += rng.normal(0, rng.uniform(0.025, 0.045) / snr, shape)
        img *= bias
        # partial-volume: slight acquisition blur
        img = ndimage.gaussian_filter(img, rng.uniform(0.45, 0.75))
        img += rng.normal(0, rng.uniform(0.010, 0.022) / snr, shape)  # sensor noise
        vol[mod] = img.astype(np.float32)

    vol["label"] = labels
    vol["tissue"] = tissue
    return vol


def zscore_normalize(vol):
    """Per-volume, per-modality z-score normalisation inside the head mask."""
    mask = vol["tissue"] > BG
    for mod in ("T1", "T1Gd", "T2", "FLAIR"):
        img = vol[mod]
        mu, sd = img[mask].mean(), img[mask].std() + 1e-8
        vol[mod] = ((img - mu) / sd).astype(np.float32)
    return vol
