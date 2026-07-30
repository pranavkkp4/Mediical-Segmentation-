#!/usr/bin/env bash
# One-command reproduction of all experiments, figures, and the paper.
# Tested on CPU-only hardware (2 cores, 4 GB RAM); no GPU required.
set -e
cd "$(dirname "$0")/.."

echo "[1/5] Generating synthetic cohort (60 volumes, ~2 min)"
python3 src/gen_dataset.py

echo "[2/5] Training U-Net and Attention U-Net (~40 min total on 2 CPU cores)"
python3 src/train.py --name unet
python3 src/train.py --name attn

echo "[3/5] Full evaluation: clean, corruption sweep, MC dropout, selective prediction"
python3 src/evaluate.py

echo "[4/5] Timing benchmark"
python3 src/timing.py

echo "[5/5] Generating figures and the paper HTML"
python3 src/figures.py
python3 src/build_paper.py

echo "Done. Results in results/, figures in figs/, paper in paper/final.html"
