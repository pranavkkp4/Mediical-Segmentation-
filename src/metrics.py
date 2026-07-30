"""Evaluation metrics: segmentation quality + uncertainty quality."""
import numpy as np
from scipy import ndimage

# composite BraTS regions from multi-class labels (0 bg, 1 NCR/NET, 2 ED, 4 ET)
REGIONS = {
    "ET": lambda y: y == 4,
    "TC": lambda y: (y == 4) | (y == 1),
    "WT": lambda y: y > 0,
}


def dice(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0 if pred.sum() == gt.sum() else 0.0
    return 2.0 * inter / denom


def iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return inter / union


def hd95(pred, gt):
    """95th-percentile Hausdorff surface distance in pixels."""
    if pred.sum() == 0 or gt.sum() == 0:
        return np.nan
    sp = np.argwhere(pred)
    sg = np.argwhere(gt)
    a = ndimage.distance_transform_edt(~gt)[tuple(sp.T)]
    b = ndimage.distance_transform_edt(~pred)[tuple(sg.T)]
    return float(np.percentile(np.concatenate([a, b]), 95))


def boundary_dice(pred, gt, tol=2):
    """Dice computed on boundary regions dilated by `tol` pixels."""
    def boundary(m):
        er = ndimage.binary_erosion(m, border_value=0)
        return m & ~er
    bp, bg_ = boundary(pred), boundary(gt)
    bp_d = ndimage.binary_dilation(bp, iterations=tol)
    bg_d = ndimage.binary_dilation(bg_, iterations=tol)
    inter = (bp & bg_d).sum() + (bg_ & bp_d).sum()
    denom = bp.sum() + bg_.sum()
    if denom == 0:
        return 1.0
    return float(inter / denom)


def ece(confs, corrects, n_bins=10):
    """Expected calibration error on confidence vs correctness arrays."""
    confs = np.asarray(confs); corrects = np.asarray(corrects)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1])
        if m.sum() > 0:
            e += m.mean() * abs(confs[m].mean() - corrects[m].mean())
    return float(e)


def uce(uncert, errors, n_bins=10):
    """Uncertainty calibration error: |mean uncertainty - mean error| per bin."""
    uncert = np.asarray(uncert); errors = np.asarray(errors)
    qs = np.quantile(uncert, np.linspace(0, 1, n_bins + 1))
    e, total = 0.0, 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (uncert >= qs[i]) & (uncert < qs[i + 1])
        else:
            m = (uncert >= qs[i]) & (uncert <= qs[i + 1])
        if m.sum() > 10:
            e += m.mean() * abs(uncert[m].mean() - errors[m].mean())
            total += m.mean()
    return float(e / (total + 1e-12))


def auroc(scores, labels):
    """Rank-based AUROC with tie correction."""
    scores = np.asarray(scores); labels = np.asarray(labels).astype(bool)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    avg = np.bincount(inv, ranks) / cnt
    ranks = avg[inv]
    n_pos = labels.sum(); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(scores, labels):
    """Return (fpr, tpr) arrays for ROC plotting."""
    scores = np.asarray(scores); labels = np.asarray(labels).astype(bool)
    ths = np.unique(scores)[::-1]
    fpr, tpr = [0.0], [0.0]
    P, N = labels.sum(), (~labels).sum()
    for t in ths:
        pred = scores >= t
        tpr.append((pred & labels).sum() / max(P, 1))
        fpr.append((pred & ~labels).sum() / max(N, 1))
    fpr.append(1.0); tpr.append(1.0)
    return np.array(fpr), np.array(tpr)


def pearson(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])
