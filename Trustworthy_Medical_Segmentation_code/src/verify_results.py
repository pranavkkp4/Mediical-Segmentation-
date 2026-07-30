"""Verify that reported results are backed by generated test artifacts."""
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from metrics import auroc, pearson
from paths import DATASET_PATH, FIGS_DIR, PAPER_DIR, RESULTS_DIR


REQUIRED_RESULTS = [
    "results.json",
    "raw_mc.npz",
    "unet_history.json",
    "attn_history.json",
    "timing.json",
    "fig7_meta.json",
]
REQUIRED_FIGS = [f"fig{i}_{suffix}.png" for i, suffix in [
    (1, "dataset"),
    (2, "corruption_bars"),
    (3, "severity"),
    (4, "radar_heatmap"),
    (5, "unc_scatter"),
    (6, "roc"),
    (7, "qualitative"),
    (8, "selective"),
]]


def walk_numbers(value, path="root"):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from walk_numbers(child, f"{path}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from walk_numbers(child, f"{path}[{i}]")
    elif isinstance(value, float):
        yield path, value


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close_or_null(observed, expected, name, tol=1e-6):
    if expected is None:
        require(observed is None, f"{name}: expected null, got {observed}")
        return
    require(observed is not None, f"{name}: expected finite value, got null")
    require(abs(float(observed) - float(expected)) <= tol,
            f"{name}: {observed} != {expected}")


def nullable_metric(value):
    return None if value is None or not math.isfinite(float(value)) else float(value)


def main():
    for filename in REQUIRED_RESULTS:
        require((RESULTS_DIR / filename).exists(), f"missing results artifact: {filename}")
    require(DATASET_PATH.exists(), "missing dataset artifact: data/dataset.npz")
    require((PAPER_DIR / "final.html").exists(), "missing paper/final.html")
    for filename in REQUIRED_FIGS:
        require((FIGS_DIR / filename).exists(), f"missing figure: {filename}")

    results = json.load(open(RESULTS_DIR / "results.json"))
    for path, value in walk_numbers(results):
        require(math.isfinite(value), f"non-finite numeric value in results JSON: {path}")

    data = np.load(DATASET_PATH)
    split, labels = data["split"], data["labels"]
    test_idx = np.where(split == 2)[0]
    test_tumor = [i for i in test_idx if labels[i].max() > 0]
    require(results["n_test"] == len(test_idx), "n_test does not match dataset split")
    require(results["n_test_tumor"] == len(test_tumor), "n_test_tumor does not match labels")

    raw = np.load(RESULTS_DIR / "raw_mc.npz")
    fail_dice = results["fail_dice"]
    for key, metrics in results["mc"].items():
        sl_dice = raw[f"{key}|sl_dice"]
        sl_unc = raw[f"{key}|sl_unc"]
        sl_err = raw[f"{key}|sl_err"]
        close_or_null(metrics["dice"], float(sl_dice.mean()), f"{key}.dice")
        close_or_null(metrics["unc_err_r"], nullable_metric(pearson(sl_unc, sl_err)),
                      f"{key}.unc_err_r")
        failures = (sl_dice < fail_dice).astype(int)
        close_or_null(metrics["fail_auroc"], nullable_metric(auroc(sl_unc, failures)),
                      f"{key}.fail_auroc")

    final_html = open(PAPER_DIR / "final.html", encoding="utf-8").read()
    leftover = re.findall(r"\[\[[A-Za-z0-9_]+\]\]", final_html)
    require(not leftover, f"paper/final.html still contains unreplaced tokens: {leftover}")
    print("verified results, raw MC summaries, figures, and paper artifacts")


if __name__ == "__main__":
    main()
