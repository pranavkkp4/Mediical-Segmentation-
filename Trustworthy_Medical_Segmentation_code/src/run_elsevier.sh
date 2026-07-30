#!/usr/bin/env bash
# Extended Elsevier experiment track.  Expected to take several hours on CPU.
set -e
cd "$(dirname "$0")/.."

python3 src/gen_dataset.py
python3 src/train.py --name unet
python3 src/train.py --name attn
python3 src/train.py --name resunet
python3 src/evaluate.py --models unet,attn,resunet
python3 src/timing.py
python3 src/figures.py
python3 src/attention_maps.py
python3 src/make_graphical_abstract.py
python3 src/mc_dropout_ablation.py --execute-training
python3 src/elsevier_cv.py --execute-training
python3 src/generate_elsevier_results.py
