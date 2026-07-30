# Trustworthy Medical Segmentation

This repository contains a reproducible study of uncertainty-aware 2D brain-tumor
segmentation under clinically motivated MRI degradation. We compare U-Net, Attention
U-Net, and ResUNet, estimate uncertainty with Monte Carlo dropout, and evaluate
segmentation quality, calibration, and failure detection.

The study uses a procedurally generated multimodal MRI phantom cohort, not patient
data. It is intended as a controlled research benchmark and not for clinical use.

## Repository layout

- `Trustworthy_Medical_Segmentation_code/` — simulator, models, training, evaluation,
  ablations, cross-validation, and result-generation scripts.
- `MedicalSegmentationArxiv/` — manuscript source shared by the paper variants.
- `MedicalSegmentationElsevier/` — Elsevier `elsarticle` manuscript, highlights,
  CRediT statement, graphical abstract, and a self-contained submission bundle.

## Reproduce the experiments

Install the required packages:

```bash
pip install numpy scipy torch matplotlib pillow
```

From `Trustworthy_Medical_Segmentation_code/`, run the original fixed-split study:

```bash
python src/gen_dataset.py
python src/train.py --name unet
python src/train.py --name attn
python src/evaluate.py --models unet,attn
```

To reproduce the extended Elsevier revision, train the three baselines, run the
dropout ablation and patient-level five-fold cross-validation, then render the
results section:

```bash
python src/mc_dropout_ablation.py --execute-training
python src/elsevier_cv.py --execute-training
python src/generate_elsevier_results.py
```

The full extended revision is CPU-intensive. The generated metrics are written to
`results/elsevier_ablation/` and `results/elsevier_cv/`.

## Build the Elsevier paper

```bash
cd MedicalSegmentationElsevier
python prepare_submission.py
cd submission_source
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The final submission-ready PDF is `MedicalSegmentationElsevier/submission_source/main.pdf`.

## Main outputs

The completed revision reports:

- 5-fold patient-level cross-validation with mean and standard deviation for Dice,
  HD95, uncertainty calibration error, and failure-detection AUROC.
- Paired Wilcoxon tests for U-Net versus Attention U-Net.
- Dropout-rate and MC-pass-count ablations.
- Attention-gate visualizations under clean, Gaussian-noise, and contrast-shift inputs.

## License and use

Please verify the cited sources, author details, and journal requirements before any
formal submission. The code and synthetic data workflow are provided for research and
educational use.
