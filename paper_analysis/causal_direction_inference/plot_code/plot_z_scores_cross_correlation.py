"""Box plots of the twin z-scores and the cross-time z-scores for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (two genes: no interaction, A->B, A-|B, A-|B & B-|A, A-|B & B->A, A->B & B->A).
Produces : z_rho_t2.pdf, z_rho_s_t2.pdf, z_rho_delta_t2.pdf  (twin statistics at t2 = 20 h, twin pairs of the t2 group),
           z_dagger.pdf  (cross-time z-scores of the cross group: solid boxes z_dag_xy = X(t1) vs Y(t2), dashed boxes z_dag_yx = Y(t1) vs X(t2)).
           One box per scenario, 100 replicates; twin pairs split 1500 : 3000 : 1500 (1:2:1 as t1 : cross group : t2).
Input    : analysis_data/twin_cross_correlation_z_scores.csv (made by analysis_code/twin_cross_correlation_z_scores.py);
           columns scenario, rep, z_rho_tb, z_rho_s_tb, z_rho_Delta_tb, z_dag_xy, z_dag_yx. No analysis is done here.
Also saves the exact plotted values to plot_data/z_scores_plot_data.csv (long format: scenario, rep, statistic, value).
Y axes   : z_rho and z_rho_s share the same y-axis limits.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), unfilled boxes without outliers,
           dashed lines at +-1.96, one colour per scenario.

Usage    : python plot_z_scores_cross_correlation.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box, pdf_width, save_checked
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

# %% Settings
THRESHOLD = 1.96                                  # dashed lines at +-THRESHOLD
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \dashv \mathrm{A}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]
# plot name -> (columns drawn, y label, pdf name); two columns = solid (first) and dashed (second) boxes
PLOTS = {"z_rho": (["z_rho_tb"], r"$z$-score of expression correlation $z_\rho$", "z_rho_t2.pdf"),
         "z_rho_s": (["z_rho_s_tb"], r"$z$-score of twin-shared correlation $z_{\rho_s}$", "z_rho_s_t2.pdf"),
         "z_rho_Delta": (["z_rho_Delta_tb"], r"$z$-score of twin-difference correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_t2.pdf"),
         "z_dagger": (["z_dag_xy", "z_dag_yx"], r"$z$-score of cross-time correlation $z_{\rho^\dagger}$", "z_dagger.pdf")}
SHARED_YLIM = ("z_rho", "z_rho_s")                  # statistics drawn with the same y-axis limits

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
used = sorted({c for columns, _, _ in PLOTS.values() for c in columns})
long = data.melt(id_vars=["scenario", "rep"], value_vars=used, var_name="statistic", value_name="value")
long.to_csv(os.path.join(args.plot_data_dir, "z_scores_plot_data.csv"), index=False)        # exactly what is plotted


#     box["boxes"][i].set_facecolor("none")
#     box["boxes"][i].set_edgecolor(colour)
#     box["boxes"][i].set_linewidth(2)
#         box["boxes"][i].set_linestyle("--")
#     box["medians"][i].set_color(colour)
#     box["medians"][i].set_linewidth(2)


# # z_rho and z_rho_s are drawn on the same y-axis limits (the union of the two automatic ranges)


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
    fs.direction_legend(ax, names, line_pt=LINE_PT)


# %% Run
finish = fs.save_checked


AXES_H_PT_OF = {}
WIDTH_PT_OF = {}
Y_TOP_OF = {"z_dagger": 20}  # (user) y axis reaches +20 (tick 20 marked)


def save_box_plot(fig, ax, path, axes_h=BOX_AXES_H_PT, total_w=BOX_WIDTH_PT):
    """Axes BOX_AXES_H_PT high, PDF exactly BOX_WIDTH_PT wide (paper_analysis.plot_helpers.figure_style.save_box_plot)."""
    fs.save_box_plot(fig, ax, path, total_w, axes_h)

PAPER_YLABELS = {"z_rho": "$z$-score of expression\ncorrelation $z_\\rho$", "z_rho_s": "$z$-score of twin-shared\ncorrelation $z_{\\rho_s}$",
                 "z_rho_Delta": "$z$-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$", "z_dagger": "$z$-score of cross-time\ncorrelation $z_{\\rho^\\dagger}$"}
figures = []
for name, (columns, ylabel, pdf_name) in PLOTS.items():
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    positions = range(1, len(SCENARIOS) + 1)
    for k, column in enumerate(columns):
        shift = 0 if len(columns) == 1 else (-0.2 if k == 0 else 0.2)
        values = [data.loc[data.scenario == s, column].dropna().values for s in SCENARIOS]
        box = ax.boxplot(values, positions=[p + shift for p in positions], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.3)
        for i, v in enumerate(values):                                          # z-scores: significant at |z| > 1.96
            paper_box(box, i, sign_colour(np.median(v), THRESHOLD), dashed=(k == 1))
    if len(columns) == 2:
        direction_legend(ax, [r"$z(\hat{\rho}^{\dagger}_{1 \to 2})$", r"$z(\hat{\rho}^{\dagger}_{2 \to 1})$"])
    paper_axes(ax, PAPER_YLABELS[name])
    figures.append((name, fig, ax, pdf_name))
shared = [ax.get_ylim() for name, fig, ax, pdf_name in figures if name in SHARED_YLIM]      # z_rho and z_rho_s on the same y limits
for name, fig, ax, pdf_name in figures:
    if name in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
    if name in Y_TOP_OF:  # (user) y axis up to this value so its tick is marked
        ax.set_ylim(top=max(ax.get_ylim()[1], Y_TOP_OF[name]))
    save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name), AXES_H_PT_OF.get(name, BOX_AXES_H_PT), WIDTH_PT_OF.get(name, BOX_WIDTH_PT))
