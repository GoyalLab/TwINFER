"""Box plots of the z-scores of the directed score T = sign(rho_cross) * (|rho_cross| - |rho_s|) for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (same style, scenarios and 100 replicates as plot_z_scores_cross_correlation.py).
Produces : z_directed_score_bootstrap.pdf   z = T / SD of the clone bootstrap

           z_rho_cross_minus_rho_s.pdf      z_rho_dag_minus_rho_s = (|rho_cross| - |rho_s|) / jackknife SE, the direction test (z_h = h-corrected SD: ..._h_corrected.pdf) (see directed_score_z_scores.py)
           z_signed_rho_cross_minus_rho_s.pdf   sign(rho_cross) * z_rho_dag_minus_rho_s of the same direction (user)
           (a statistic missing or empty in the table is skipped: no bootstrap at 12,000 clones)
           solid boxes: X(t1) -> Y(t2) (xy), dashed boxes: Y(t1) -> X(t2) (yx); dashed horizontal lines at +-1.96.
Input    : analysis_data/directed_score_z_scores.csv (made by analysis_code/directed_score_z_scores.py). No analysis is done here.
Also saves the plotted values to plot_data/directed_score_z_plot_data.csv (long format: scenario, rep, statistic, value).
Usage    : python plot_directed_score_z.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box, pdf_width, save_checked
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

# %% Settings
THRESHOLD = 1.96
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \dashv \mathrm{A}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]
YLABEL = r"$z$-score of $\mathrm{sign}(\hat{\rho}^{\dagger})\,(|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|)$"
PLOTS = {"z_boot": "z_directed_score_bootstrap.pdf",
         "z_h": "z_rho_cross_minus_rho_s_h_corrected.pdf", "z_rho_dag_minus_rho_s": "z_rho_cross_minus_rho_s.pdf",
         "z_rho_dag_minus_rho_s_signed": "z_signed_rho_cross_minus_rho_s.pdf"}
YLABELS = {"z_h": r"$z$-score of $|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$"}  # z_h is the unsigned difference (the direction test); others: YLABEL

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "directed_score_z_scores_12k.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
# (user) signed direction test: z_rho_dag_minus_rho_s multiplied by the sign of rho_cross of the same direction (r_xy / r_yx in the table),
# i.e. sign(rho_cross) (|rho_cross| - |rho_s|) / SD; positive = activation, negative = repression. Only a sign flip, saved in plot_data.
for d in ("xy", "yx"):
    if f"z_rho_dag_minus_rho_s_{d}" in data and f"r_{d}" in data:
        data[f"z_rho_dag_minus_rho_s_signed_{d}"] = np.sign(data[f"r_{d}"]) * data[f"z_rho_dag_minus_rho_s_{d}"]
# statistics missing or empty in this table are skipped (12,000 clones: no bootstrap; tables made before 2026-11-17: no z_h)
PLOTS = {p: f for p, f in PLOTS.items() if all(f"{p}_{d}" in data and data[f"{p}_{d}"].notna().any() for d in ("xy", "yx"))}
used = [f"{p}_{d}" for p in PLOTS for d in ("xy", "yx")]
data.melt(id_vars=["scenario", "rep"], value_vars=used, var_name="statistic", value_name="value").to_csv(
    os.path.join(args.plot_data_dir, "directed_score_z_plot_data.csv"), index=False)


#     box["boxes"][i].set_facecolor("none")
#     box["boxes"][i].set_edgecolor(colour)
#     box["boxes"][i].set_linewidth(2)
#         box["boxes"][i].set_linestyle("--")
#     box["medians"][i].set_color(colour)
#     box["medians"][i].set_linewidth(2)


# ================================================================================================================================
# PAPER STYLE (user): every plot its own PDF; Arial (X / A / B as text, only the arrow glyphs from Computer Modern), axis labels
# and tick numbers 8 pt, legend 6 pt (nothing below 6 pt, checked), every line 0.5 pt. Box plots: BOX_WIDTH_PT wide including all text
# (measured on the written PDF), axes BOX_AXES_H_PT high, legend above the axes. Matrices: the 2 x 2 square is MATRIX_PT.
# ================================================================================================================================
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT, MATRIX_PT = 0.5, 150, 90, 43
COLOUR_OF = dict(zip(SCENARIOS, COLOURS))                                       # each network keeps its colour
SCENARIOS = ["A_B", "A_to_B", "A_and_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A"]   # order of the user's notation 1-6
COLOURS = [COLOUR_OF[s] for s in SCENARIOS]
PAPER_LABELS = ["1", "2", "3", "4", "5", "6"]

# box colour as in the old figure (plot_v2.ipynb rule) in the benchmark ground-truth colours (plot_ground_truth_50pt.py):
# blue = median significantly positive, red = significantly negative, grey = not significant (|median z| <= 1.96); second direction dotted
ACTIVATION, REPRESSION, NOT_SIGNIFICANT = "#2c52a0", "#d03031", "#8C8C8C"
sign_colour = lambda median, threshold: ACTIVATION if median > threshold else (REPRESSION if median < -threshold else NOT_SIGNIFICANT)
DIRECTION_NAMES = [r"X(t$_\mathregular{1}$)$\rightarrow$Y(t$_\mathregular{2}$)", r"Y(t$_\mathregular{1}$)$\rightarrow$X(t$_\mathregular{2}$)"]


FLIERPROPS = {"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": 0.5}  # outliers: open circles beyond 1.5 IQR


# %% Functions
def paper_box(box, i, colour, dashed=False):
    """Unfilled box in one colour, LINE_PT thick (paper_analysis.plot_helpers.figure_style.paper_box)."""
    fs.paper_box(box, i, colour, dashed, line_pt=LINE_PT)


def paper_axes(ax, ylabel):
    """Axes of the box-plot row (paper_analysis.plot_helpers.figure_style.style_box_axes)."""
    fs.style_box_axes(ax, ylabel, PAPER_LABELS)


def direction_legend(ax, names=DIRECTION_NAMES):
    """Solid = first direction, dotted = second; one row above the axes (paper_analysis.plot_helpers.figure_style.direction_legend)."""
    fs.direction_legend(ax, names, line_pt=LINE_PT, handlelength=1.5, handletextpad=0.3, columnspacing=0.8)


# %% Run
finish = fs.save_checked


SIZE_OF = {}


def save_box_plot(fig, ax, path, total_w=BOX_WIDTH_PT, axes_h=BOX_AXES_H_PT):
    """Axes BOX_AXES_H_PT high, PDF exactly BOX_WIDTH_PT wide (paper_analysis.plot_helpers.figure_style.save_box_plot)."""
    fs.save_box_plot(fig, ax, path, total_w, axes_h)

PAPER_YLABELS = {"z_h": "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$ ($h$-corrected)", "z_rho_dag_minus_rho_s": "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$",
                  "z_rho_dag_minus_rho_s_signed": "$\\mathrm{sign}(\\hat{\\rho}^{\\dagger})\\,\\times$ $z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$"}
PAPER_YLABEL = "$z$-score of $\\mathrm{sign}(\\hat{\\rho}^{\\dagger})$\n$(|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|)$"
for prefix, pdf_name in PLOTS.items():
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    positions = range(1, len(SCENARIOS) + 1)
    for k, d in enumerate(("xy", "yx")):
        values = [data.loc[data.scenario == s, f"{prefix}_{d}"].dropna().values for s in SCENARIOS]
        box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.3)
        for i, v in enumerate(values):                                          # z-scores: significant at |z| > 1.96
            paper_box(box, i, sign_colour(np.median(v), THRESHOLD), dashed=(k == 1))
    direction_legend(ax)
    paper_axes(ax, PAPER_YLABELS.get(prefix, PAPER_YLABEL))
    save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name), *SIZE_OF.get(prefix, (BOX_WIDTH_PT, BOX_AXES_H_PT)))
