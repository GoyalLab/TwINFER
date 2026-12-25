"""Box plots of the cross-time correlation scores for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (companion of plot_z_scores_cross_correlation.py, same style, same six scenarios and 100 replicates).
Produces : rho_cross.pdf                 rho_dag_xy (solid) and rho_dag_yx (dashed), the cross-time correlations of the cross group
           rho_cross_minus_rho_s.pdf     |rho_dag| - |rho_s|  (xy solid, yx dashed); rho_s at t2, the twin-shared correlation of the t2 group
           test_rho_cross_plus_rho_delta.pdf   TEST plot: |rho_dag| + |rho_Delta| (xy solid, yx dashed); rho_Delta at t2 is the twin-difference correlation
Input    : analysis_data/twin_cross_correlation_z_scores.csv (columns rho_dag_xy, rho_dag_yx, rho_s_tb, rho_Delta_tb). No analysis is done here.
Also saves the exact plotted values to plot_data/cross_correlation_scores_plot_data.csv (long format: scenario, rep, statistic, value).
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), unfilled boxes without outliers, one colour per scenario.
           Dashed horizontal line at 0. rho_cross.pdf also gets dotted +-1.96/sqrt(N_cross-1) lines (N_cross = cross-group pairs read from the data, 3000 at 6000 clones,
           the 95% null range of a Spearman correlation); the difference/sum plots have no such threshold and only the zero line.

Use --data/--out-dir/--plot-data-dir to plot another table, e.g. the 12,000-clone merged one.
Usage    : python plot_cross_correlation_scores.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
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
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \dashv \mathrm{A}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]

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
# the plotted quantities (xy = X(t1) vs Y(t2) solid, yx = Y(t1) vs X(t2) dashed)
data["rho_cross_xy"], data["rho_cross_yx"] = data["rho_dag_xy"], data["rho_dag_yx"]
for d in ("xy", "yx"):
    data[f"abs_rho_cross_{d}_minus_abs_rho_s"] = data[f"rho_dag_{d}"].abs() - data["rho_s_tb"].abs()
    data[f"abs_rho_cross_{d}_plus_abs_rho_Delta"] = data[f"rho_dag_{d}"].abs() + data["rho_Delta_tb"].abs()
N_CROSS = int(data["N_cross"].median())           # cross-group pairs (3000 at 6000 clones, 6000 at 12,000 clones)
THRESHOLD = 1.96 / (N_CROSS - 1) ** 0.5           # ~0.0358
PLOTS = {"rho_cross": (["rho_cross_xy", "rho_cross_yx"], r"cross-time correlation $\hat{\rho}^{\dagger}$", "rho_cross.pdf"),
         "minus": (["abs_rho_cross_xy_minus_abs_rho_s", "abs_rho_cross_yx_minus_abs_rho_s"],
                   r"$|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$", "rho_cross_minus_rho_s.pdf"),
         "plus": (["abs_rho_cross_xy_plus_abs_rho_Delta", "abs_rho_cross_yx_plus_abs_rho_Delta"],
                  r"$|\hat{\rho}^{\dagger}| + |\hat{\rho}_\Delta|$ (test)", "test_rho_cross_plus_rho_delta.pdf")}
used = [c for columns, _, _ in PLOTS.values() for c in columns]
data.melt(id_vars=["scenario", "rep"], value_vars=used, var_name="statistic", value_name="value").to_csv(
    os.path.join(args.plot_data_dir, "cross_correlation_scores_plot_data.csv"), index=False)       # exactly what is plotted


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
    fs.direction_legend(ax, names, line_pt=LINE_PT)


# %% Run
finish = fs.save_checked


def save_box_plot(fig, ax, path):
    """Axes BOX_AXES_H_PT high, PDF exactly BOX_WIDTH_PT wide (paper_analysis.plot_helpers.figure_style.save_box_plot)."""
    fs.save_box_plot(fig, ax, path, BOX_WIDTH_PT, BOX_AXES_H_PT)

PAPER_YLABELS = {"rho_cross": "cross-time\ncorrelation $\\hat{\\rho}^{\\dagger}$", "minus": "$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$",
                 "plus": "$|\\hat{\\rho}^{\\dagger}| + |\\hat{\\rho}_\\Delta|$ (test)"}
# significance used for the colour: rho_cross -> |rho| > 1.96 / sqrt(N_cross - 1) (= |z_dag| > 1.96); |rho_cross| - |rho_s| -> z_rho_dag_minus_rho_s, the direction test with its jackknife standard error (directed-score table
# of the same systems, next to --data); the test plot stays grey
directed_name = "directed_score_z_scores_12k.csv" if args.data.endswith("_12k.csv") else "directed_score_z_scores.csv"
directed = pd.read_csv(os.path.join(os.path.dirname(args.data), directed_name)).set_index(["scenario", "rep"])
SIGNIFICANCE = {"rho_cross_xy": ("rho_dag_xy", THRESHOLD), "rho_cross_yx": ("rho_dag_yx", THRESHOLD),
                "abs_rho_cross_xy_minus_abs_rho_s": ("z_rho_dag_minus_rho_s_xy", 1.96), "abs_rho_cross_yx_minus_abs_rho_s": ("z_rho_dag_minus_rho_s_yx", 1.96)}  # z_rho_dag_minus_rho_s, was z_h
for column, (source, _) in SIGNIFICANCE.items():
    if source.startswith(("z_h", "z_rho_dag_minus_rho_s")):
        data[source] = directed[source].reindex(pd.MultiIndex.from_frame(data[["scenario", "rep"]])).to_numpy()
for name, (columns, ylabel, pdf_name) in PLOTS.items():
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    ax.axhline(0, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    if name == "rho_cross":
        for sign in (1, -1):
            ax.axhline(sign * THRESHOLD, linestyle=":", color="black", linewidth=LINE_PT, alpha=0.7)
    positions = range(1, len(SCENARIOS) + 1)
    for k, column in enumerate(columns):
        values = [data.loc[data.scenario == s, column].dropna().values for s in SCENARIOS]
        box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.3)
        for i, s_ in enumerate(SCENARIOS):
            if column in SIGNIFICANCE:
                source, threshold = SIGNIFICANCE[column]
                colour = sign_colour(np.median(data.loc[data.scenario == s_, source].dropna()), threshold)
            else:
                colour = NOT_SIGNIFICANT
            paper_box(box, i, colour, dashed=(k == 1))
    direction_legend(ax)
    paper_axes(ax, PAPER_YLABELS[name])
    save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name))
