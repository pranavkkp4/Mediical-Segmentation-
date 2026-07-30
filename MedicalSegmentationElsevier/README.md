# Elsevier submission package

This directory converts the manuscript to Elsevier's `elsarticle` class and contains the required supporting text files.

- `main.tex` uses `\documentclass[3p,times]{elsarticle}`.
- `highlights.txt` contains four submission bullets, each below Elsevier's 85-character limit.
- `sections/credit_author_statement.tex` contains the CRediT statement.
- `sections/data_availability.tex` contains the data-availability statement.
- `../Trustworthy_Medical_Segmentation_code/figs/graphical_abstract.{png,pdf}` is the graphical abstract.

## Generate the revision evidence

From `Trustworthy_Medical_Segmentation_code`:

```bash
python src/mc_dropout_ablation.py --execute-training
python src/elsevier_cv.py --execute-training
python src/attention_maps.py
python src/make_graphical_abstract.py
python src/generate_elsevier_results.py
```

The first two commands are deliberately not run by default: they retrain 19 models and need several hours on the documented CPU-only machine. The renderer writes `sections/cv_results_generated.tex`, which `main.tex` includes automatically. Review the generated data and LaTeX before submission; the original fixed-split numbers remain clearly attributable to the original protocol.

## Compile

Install Elsevier's `elsarticle` class, then compile `main.tex` with BibTeX. To create a self-contained upload directory, run:

```bash
python prepare_submission.py
```

This produces `submission_source/` with the LaTeX sections, bibliography, figures, Highlights, and graphical abstract.
