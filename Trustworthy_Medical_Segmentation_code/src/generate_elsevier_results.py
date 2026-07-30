"""Render completed revision experiments into a data-driven LaTeX section."""
import argparse
import json
from pathlib import Path

from paths import RESULTS_DIR


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "MedicalSegmentationElsevier" / "sections" / "cv_results_generated.tex"
MODELS = {"unet": "U-Net", "attn": "Attention U-Net", "resunet": "ResUNet"}
CORRUPTIONS = {
    "gaussian_noise": "Gaussian", "motion_blur": "Motion", "defocus_blur": "Defocus",
    "low_resolution": "Low res.", "contrast_shift": "Contrast", "brightness_shift": "Brightness",
    "occlusion": "Occlusion", "jpeg_compression": "JPEG",
}


def ms(value):
    """Format an aggregate metric without silently replacing missing data."""
    if value["mean"] is None:
        return "--"
    return f"{value['mean']:.3f} $\\pm$ {value['std']:.3f}"


def pformat(value):
    if value is None:
        return "--"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def cv_section(data):
    summary = data["summary"]
    rows = []
    for key, label in MODELS.items():
        rows.append(
            f"{label} & {ms(summary[key]['clean_dice'])} & {ms(summary[key]['hd95'])} & "
            f"{ms(summary[key]['uce'])} & {ms(summary[key]['auroc'])} \\\\"
        )
    severity_rows = []
    for key, label in CORRUPTIONS.items():
        values = " & ".join(ms(summary[model]["severity3_dice"][key]) for model in MODELS)
        severity_rows.append(f"{label} & {values} \\\\")
    test_rows = []
    for key, value in data["paired_tests"].items():
        label = "Clean" if key == "clean" else CORRUPTIONS[key]
        test_rows.append(
            f"{label} & {value['attention_minus_unet']:.3f} & "
            f"{value['n_volumes']} & {pformat(value['p_value'])} \\\\"
        )
    return """\\section{Five-fold cross-validation and ablations}
\\label{sec:revision-results}

We generated the following values from patient-disjoint outer folds. We assessed UCE
and failure AUROC under severity-3 Gaussian noise; lower UCE and HD95 are better.

\\begin{table*}[!t]
\\caption{Five-fold patient-level cross-validation summary (mean $\\pm$ SD).}
\\label{tab:cv-summary}
\\centering
\\begin{tabular}{lcccc}
\\hline
Backbone & Dice & HD95 (px) & UCE & Failure AUROC \\\\
\\hline
""" + "\n".join(rows) + """
\\hline
\\end{tabular}
\\end{table*}

\\begin{table*}[!t]
\\caption{Whole-tumour Dice at severity 3 across the three backbones (five-fold mean $\\pm$ SD).}
\\label{tab:three-backbone-s3}
\\centering
\\begin{tabular}{lccc}
\\hline
Corruption & U-Net & Attention U-Net & ResUNet \\\\
\\hline
""" + "\n".join(severity_rows) + """
\\hline
\\end{tabular}
\\end{table*}

For the paired Wilcoxon tests, we used one mean Dice value per held-out volume. This
avoids overstating significance by treating correlated adjacent slices as independent.

\\begin{table}[!t]
\\caption{Paired U-Net versus Attention U-Net tests. $\\Delta$ is attention minus U-Net Dice.}
\\label{tab:paired-tests}
\\centering
\\begin{tabular}{lccc}
\\hline
Condition & $\\Delta$ Dice & $n$ volumes & $p$ \\\\
\\hline
""" + "\n".join(test_rows) + """
\\hline
\\end{tabular}
\\end{table}
"""


def ablation_section(data):
    rate_rows = [f"{row['p']:.2f} & {row['clean_dice']:.3f} & {row['uce']:.3f} \\\\"
                 for row in data["dropout_rate_sweep"]]
    pass_rows = [f"{row['T']} & {row['auroc']:.3f} & {row['latency_ms']:.1f} \\\\"
                 for row in data["pass_count_sweep"]]
    return """\\subsection{MC-dropout parameter ablation}

Figure~\\ref{fig:dropout-rate} shows how clean Dice changes relative to severity-3
Gaussian-noise UCE across dropout rates. Our latency measurement excludes corruption
generation, metric calculation, and disk I/O.

\\begin{figure}[!t]
\\centering
\\includegraphics[width=\\columnwidth]{figures/fig10_dropout_rate_ablation.pdf}
\\caption{Dropout-rate ablation: clean Dice versus severity-3 Gaussian-noise UCE.}
\\label{fig:dropout-rate}
\\end{figure}

\\begin{table}[!t]
\\caption{MC-dropout rate sweep.}
\\centering
\\begin{tabular}{lcc}
\\hline
$p$ & Clean Dice & UCE \\\\
\\hline
""" + "\n".join(rate_rows) + """
\\hline
\\end{tabular}
\\end{table}

\\begin{figure}[!t]
\\centering
\\includegraphics[width=\\columnwidth]{figures/fig11_pass_count_ablation.pdf}
\\caption{MC pass-count trade-off between failure AUROC and MC inference latency.}
\\label{fig:pass-count}
\\end{figure}

\\begin{table}[!t]
\\caption{MC pass-count sweep under severity-3 Gaussian noise.}
\\centering
\\begin{tabular}{rcc}
\\hline
$T$ & Failure AUROC & Latency (ms/slice) \\\\
\\hline
""" + "\n".join(pass_rows) + """
\\hline
\\end{tabular}
\\end{table}

\\subsection{Attention-gate response under corruption}

Figure~\\ref{fig:attention-gates} shows the coarsest gate's coefficient map,
$\\alpha^l$, for matched clean, severity-3 Gaussian-noise, and severity-3
contrast-shift inputs. We use these maps as an interpretive visual aid, not as
causal evidence for a specific failure mechanism.

\\begin{figure*}[!t]
\\centering
\\includegraphics[width=0.76\\textwidth]{figures/fig9_attention_gates.pdf}
\\caption{Attention-gate coefficients under clean and corrupted inputs.}
\\label{fig:attention-gates}
\\end{figure*}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    paths = (RESULTS_DIR / "elsevier_cv" / "cv_results.json",
             RESULTS_DIR / "elsevier_ablation" / "ablation_results.json")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("run revision experiments first; missing: " + ", ".join(missing))
    cv, ablation = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cv_section(cv) + ablation_section(ablation), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
