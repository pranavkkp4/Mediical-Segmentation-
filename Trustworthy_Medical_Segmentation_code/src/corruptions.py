"""Clinically motivated corruption functions at five severity levels.

Operates on a numpy image of shape (C, H, W) (z-scored intensities) and
returns a corrupted copy. Severity is 1..5.
"""
import numpy as np
from scipy import ndimage

SEVERITIES = (1, 2, 3, 4, 5)

# per-corruption severity tables, calibrated so that severity 3 is a moderate
# clinical degradation and severity 5 is severe (Dice < ~0.6 on this cohort)
_SIGMA = {1: 0.15, 2: 0.35, 3: 0.60, 4: 0.90, 5: 1.40}       # gaussian noise
_MOTION_LEN = {1: 3, 2: 5, 3: 7, 4: 9, 5: 13}                 # motion blur
_DEFOCUS = {1: 0.7, 2: 1.0, 3: 1.4, 4: 1.8, 5: 2.6}          # defocus blur
_LOWRES = {1: 1.5, 2: 2.0, 3: 3.0, 4: 4.0, 5: 6.0}           # downsample factor
_GAMMA = {1: 0.80, 2: 0.65, 3: 0.50, 4: 0.35, 5: 0.22}       # contrast shift
_BRIGHT = {1: 0.3, 2: 0.6, 3: 1.0, 4: 1.5, 5: 2.5}           # brightness shift
_OCCL = {1: (4, 12), 2: (6, 16), 3: (8, 20), 4: (10, 24), 5: (14, 30)}  # (n, size)
_JPEG_Q = {1: 70, 2: 45, 3: 25, 4: 12, 5: 5}                 # jpeg quality

NAMES = ["gaussian_noise", "motion_blur", "defocus_blur", "low_resolution",
         "contrast_shift", "brightness_shift", "occlusion", "jpeg_compression"]


def _motion_kernel(length, angle_deg):
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    k = ndimage.rotate(k, angle_deg, reshape=False, order=1)
    k /= (k.sum() + 1e-8)
    return k


def apply_corruption(img, name, severity, rng=None):
    """img: (C, H, W) float array. Returns corrupted (C, H, W) float32."""
    rng = rng or np.random.default_rng(0)
    assert 1 <= severity <= 5
    x = img.astype(np.float32).copy()
    C, H, W = x.shape

    if name == "gaussian_noise":
        x += rng.normal(0, _SIGMA[severity], x.shape).astype(np.float32)

    elif name == "motion_blur":
        k = _motion_kernel(_MOTION_LEN[severity], rng.uniform(0, 180))
        x = np.stack([ndimage.convolve(x[c], k, mode="reflect") for c in range(C)])

    elif name == "defocus_blur":
        x = ndimage.gaussian_filter(x, (0, _DEFOCUS[severity], _DEFOCUS[severity]))

    elif name == "low_resolution":
        f = _LOWRES[severity]
        h2, w2 = max(8, int(H / f)), max(8, int(W / f))
        for c in range(C):
            down = ndimage.zoom(x[c], (h2 / H, w2 / W), order=1)
            x[c] = ndimage.zoom(down, (H / h2, W / w2), order=1)

    elif name == "contrast_shift":
        lo, hi = x.min(), x.max()
        x = (x - lo) / (hi - lo + 1e-8)
        x = np.power(np.clip(x, 0, 1), _GAMMA[severity])
        x = x * (hi - lo) + lo

    elif name == "brightness_shift":
        x += _BRIGHT[severity]

    elif name == "occlusion":
        n, s = _OCCL[severity]
        for _ in range(n):
            y = rng.integers(0, max(1, H - s))
            xx = rng.integers(0, max(1, W - s))
            x[:, y:y + s, xx:xx + s] = 0.0

    elif name == "jpeg_compression":
        from io import BytesIO
        try:
            from PIL import Image
        except ImportError:
            Image = None
        for c in range(C):
            ch = x[c]
            lo, hi = ch.min(), ch.max()
            u8 = ((ch - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
            if Image is None:
                levels = max(2, int(_JPEG_Q[severity] / 5))
                dec = np.round(u8.astype(np.float32) / 255.0 * (levels - 1))
                dec = dec / (levels - 1) * 255.0
            else:
                buf = BytesIO()
                Image.fromarray(u8).save(buf, format="JPEG", quality=_JPEG_Q[severity])
                buf.seek(0)
                dec = np.asarray(Image.open(buf).convert("L"), dtype=np.float32)
            x[c] = dec / 255.0 * (hi - lo) + lo
    else:
        raise ValueError(f"unknown corruption {name}")
    return x.astype(np.float32)
