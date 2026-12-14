"""Precision-recall curves (AUPRC) of z_rho, z_rho_s and z_rho_Delta in the parameter scan.

Figure   : parameter_scan (used by heterogeneity_vs_regulation and causal_direction_inference).
Produces : z_rho_auprc.pdf, z_rho_s_auprc.pdf, z_rho_delta_auprc.pdf (precision against recall, exact square panels; one curve per topology in
           the colours and line styles of the ROC plots).
           The legend gives each curve's AUPRC and, in brackets, the AUPRC divided by its base rate (1.0 = chance).
Input    : plot_data/auprc_curves.csv (score, curve, recall, precision) and plot_data/auprc_summary.csv, made by
           analysis_code/auprc_of_z_scores.py, which also defines the positive and negative classes. No analysis is done here.
Size     : 100 pt wide including all text, no text below 6 pt; legend under the panel.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF).
Usage    : python plot_auprc.py [--plot-data-dir DIR] [--out-dir DIR]
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import clear_of_diagonal, unit_square
fs.illustrator_style({"axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})

# %% Settings
# colours and line styles of the ROC plots (plot_roc_panels.py): the set for curves with multiple-state (two-state) systems among the positives
COLOURS = {"A_B": "#ee9127", "A_to_B": "#006937", "A_and_B": "#4292c6", "A_rep_B": "#7a5ca8"}
LINES = {"A_B": ":", "A_to_B": "-.", "A_and_B": "-", "A_rep_B": "--"}
NAMES = {"A_B": r"$\mathrm{X}\ \mathrm{Y}$", "A_to_B": r"$\mathrm{X} \rightarrow \mathrm{Y}$",
         "A_and_B": r"$\mathrm{X} \leftrightarrow \mathrm{Y}$", "A_rep_B": r"$\mathrm{X} \dashv \mathrm{Y}$"}
PLOTS = [("z_rho", "z_rho_auprc.pdf"), ("z_rho_s", "z_rho_s_auprc.pdf"), ("z_rho_Delta", "z_rho_delta_auprc.pdf")]

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
ap = argparse.ArgumentParser()
ap.add_argument("--plot-data-dir", default=os.path.join(project, "final_figure_data", "parameter_scan", "plot_data"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "parameter_scan"))
args = ap.parse_args()

# z_rho_delta, q_rho_delta, rho_delta renamed to z_rho_Delta, q_rho_Delta, rho_Delta: csvs written before the rename are read with the new names
curves = pd.read_csv(os.path.join(args.plot_data_dir, "auprc_curves.csv"))
curves["score"] = curves["score"].str.replace("rho_delta", "rho_Delta")
summary = pd.read_csv(os.path.join(args.plot_data_dir, "auprc_summary.csv"))
summary["score"] = summary["score"].str.replace("rho_delta", "rho_Delta")
summary = summary.set_index(["score", "curve"])

# ================================================================================================================================
# size rule of the user: every plot exactly 100 pt wide (all text included) and no text smaller than 6 pt.
# The panel is resized until the tight PDF is WIDTH_PT wide; legends (with the AUROC / AUPRC values) go under the panel.
# ================================================================================================================================
import matplotlib.text
from matplotlib.transforms import IdentityTransform
WIDTH_PT, MIN_FONT_PT = 100, 6
plt.rcParams.update({"font.size": 6, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2})


# %% Functions
def save_100pt(fig, ax, path, height_ratio=1.0, below=None):
    """One panel of exactly WIDTH_PT (paper_analysis.plot_helpers.figure_style.save_fixed_width)."""
    fs.save_fixed_width(fig, ax, path, WIDTH_PT, MIN_FONT_PT, height_ratio, below)


# %% Run
LEGEND = dict(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0, borderpad=0, labelspacing=0.3, handletextpad=0.5, alignment="left")

for score, pdf_name in PLOTS:
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    for curve in COLOURS:
        if (score, curve) not in summary.index:
            continue
        row, points = summary.loc[(score, curve)], curves[(curves.score == score) & (curves.curve == curve)]
        ax.plot(points.recall, points.precision, LINES[curve], color=COLOURS[curve], linewidth=0.8,
                label=f"{NAMES[curve]}  {row.AUPRC:.3f} (×{row.AUPRC_over_base:.2f})")
    legend = ax.legend(title="AUPRC (× base rate)", **LEGEND)
    unit_square(ax, "recall", "precision")
    save_100pt(fig, ax, os.path.join(args.out_dir, pdf_name), below=legend)
