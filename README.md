# Trustworthy Medical Segmentation

Reproducible code for uncertainty-aware 2D brain-tumor segmentation under
clinically motivated MRI degradation. The study compares U-Net, Attention U-Net,
and ResUNet, estimates uncertainty with Monte Carlo dropout, and evaluates
segmentation quality, calibration, and failure detection.

The experiments use a procedurally generated synthetic multimodal MRI phantom
cohort rather than patient data. This project is for research and education, not
clinical use.

## Repository layout

```text
src/                 Simulation, models, training, evaluation, and analysis
data/                Generated synthetic cohort
results/             Metrics, histories, weights, and ablation outputs
figs/                Generated figures and graphical abstracts
paper/               Generated HTML manuscript
manuscripts/arxiv/   arXiv-style manuscript source
manuscripts/elsevier/Journal submission source and upload bundle
docs/                Reproducibility notes
archive/             Exported ZIP/PDF artifacts
```

## Reproduce the fixed-split study

Install the required packages:

```bash
pip install numpy scipy torch matplotlib pillow
```

From the repository root:

```bash
bash run_all.sh
python src/verify_results.py
```

The generated dataset is written to `data/`, metrics to `results/`, figures to
`figs/`, and the completed HTML manuscript to `paper/final.html`.

## Run the extended experiments

The extended track adds the ResUNet baseline, dropout and MC-pass ablations,
attention maps, and patient-level five-fold cross-validation. It is CPU-intensive:

```bash
bash run_extended.sh
```

Revision evidence is written to `results/elsevier_ablation/` and
`results/elsevier_cv/`, and the generated LaTeX section is written to
`manuscripts/elsevier/sections/cv_results_generated.tex`.

## Build the submission source

```bash
cd manuscripts/elsevier
python prepare_submission.py
```

The self-contained upload directory is
`manuscripts/elsevier/submission_source/`.
