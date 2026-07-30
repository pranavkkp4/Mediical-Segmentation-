# Trustworthy Medical Segmentation — Reproducible Code

This repository contains the complete implementation accompanying the paper
**"Trustworthy Medical Segmentation: Uncertainty-Aware U-Net Evaluation Under
Clinical Image Degradation"** by P. Kaliaperumal and M. Kaliaperumal.

Every number, table, and figure in the paper is produced by running this code.

## Contents

| File | Purpose |
|------|---------|
| `src/phantom.py` | Biophysical phantom simulator: synthetic multimodal (T1, T1Gd, T2, FLAIR) brain tumor MRI volumes with BraTS-convention labels (NCR/NET=1, ED=2, ET=4). |
| `src/gen_dataset.py` | Generates the 60-patient cohort and extracts 2,400 axial slices (`data/dataset.npz`). |
| `src/models.py` | U-Net, Attention U-Net, and a compact 2D ResUNet baseline, with MC-dropout support. |
| `src/train.py` | Training with combined cross-entropy + soft-Dice loss, AdamW, cosine annealing, early stopping. |
| `src/corruptions.py` | Eight clinically motivated corruption functions at five severity levels. |
| `src/metrics.py` | Dice, IoU, HD95, boundary Dice, UCE, ECE, failure AUROC, ROC, Pearson r. |
| `src/evaluate.py` | Full evaluation: clean performance, 40-condition corruption sweep, MC dropout (T=30) calibration/failure detection, selective prediction. |
| `src/timing.py` | Forward-pass and MC-dropout latency benchmark. |
| `src/figures.py` | Generates Figs. 1–8 of the paper from the computed results. |
| `src/build_paper.py` | Fills the paper template with the real results → `paper/final.html`. |
| `src/verify_results.py` | Verifies that generated summaries, raw MC arrays, figures, and the final paper are internally consistent. |
| `src/elsevier_cv.py` | Patient-level 5-fold CV, matched U-Net/Attention U-Net Wilcoxon tests, and three-backbone evaluation. |
| `src/mc_dropout_ablation.py` | Dropout-rate and MC-pass-count ablations with reproducible figures. |
| `src/generate_elsevier_results.py` | Renders CV, significance, and ablation outputs into the Elsevier LaTeX section. |
| `src/attention_maps.py` | Clean versus corrupted Attention U-Net gate-coefficient maps. |
| `src/make_graphical_abstract.py` | Produces high-resolution PNG/PDF graphical-abstract assets. |
| `run_all.sh` | One-command reproduction of everything. |
| `run_elsevier.sh` | Extended Elsevier experiment track (long-running). |

## Quick start

```bash
pip install numpy scipy torch matplotlib pillow
bash run_all.sh
python src/verify_results.py
```

Total runtime on a 2-core CPU: approximately 2 hours (dataset ~2 min,
training ~40 min, evaluation ~60 min, figures ~10 min).

## Elsevier revision track

The original `run_all.sh` preserves the submitted two-backbone, fixed-split
study. For the Elsevier revision, first inspect the dry-run manifests:

```bash
python src/elsevier_cv.py
python src/mc_dropout_ablation.py
```

Then run `bash src/run_elsevier.sh` (or the individual commands). It trains the
third ResUNet baseline, runs all 8 corruptions at 5 severities for all three
models, executes five-fold cross-validation, creates the extra figures, and
writes `MedicalSegmentationElsevier/sections/cv_results_generated.tex`.
The source files for the formatted submission are in `../MedicalSegmentationElsevier/`.

## Design notes

- **Synthetic cohort.** The experiments use a synthetic phantom cohort
  (60 volumes, 64×128×128) instead of the real BraTS 2020 data so that the
  study is fully reproducible without dataset access restrictions. The
  simulator follows the BraTS protocol (four modalities, label convention,
  z-score normalisation). To evaluate on real BraTS data, replace
  `gen_dataset.py` with a loader that produces the same
  `images (N,4,H,W) / labels (N,H,W)` arrays.
- **Model size.** Networks use a base width of 12 (~1.1M parameters) so that
  training and MC-dropout inference are feasible on CPU-only hardware.
- **Determinism.** All random generators are seeded; rerunning produces
  identical numbers up to floating-point nondeterminism.
