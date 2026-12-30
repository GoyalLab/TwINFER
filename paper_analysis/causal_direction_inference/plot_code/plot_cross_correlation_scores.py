"""Box plots of the twin cross-correlations of the six causal_direction_inference scenarios.

Makes  : rho_dag.pdf: rho_dag_xy = X(t1) with Y(t2) (solid) and rho_dag_yx = Y(t1) with X(t2) (dotted), 100 replicates per scenario;
         dotted lines at +-1.96 / sqrt(N_cross - 1)
Input  : analysis_data/twin_cross_correlation_z_scores.csv
Output : final_plots/causal_direction_inference/, and the plotted values in plot_data/cross_correlation_scores_plot_data.csv
Run    : python3 plot_cross_correlation_scores.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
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
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

# %% Settings
SCENARIOS = ["X_Y", "X_to_Y", "X_rep_Y", "X_and_Y_both_repress", "X_rep_Y_Y_to_X", "X_and_Y"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
# the plotted quantities (xy = X(t1) vs Y(t2) solid, yx = Y(t1) vs X(t2) dashed)
data["rho_dag_xy"], data["rho_dag_yx"] = data["rho_dag_xy"], data["rho_dag_yx"]
N_CROSS = int(data["N_cross"].median())           # cross pairs per replicate
THRESHOLD = 1.96 / (N_CROSS - 1) ** 0.5           # ~0.0358
PLOTS = {"rho_dag": (["rho_dag_xy", "rho_dag_yx"], r"twin cross-correlation $\hat{\rho}^{\dagger}$", "rho_dag.pdf")}
used = [c for columns, _, _ in PLOTS.values() for c in columns]
data.melt(id_vars=["scenario", "replicate"], value_vars=used, var_name="statistic", value_name="value").to_csv(
    os.path.join(args.plot_data_dir, "cross_correlation_scores_plot_data.csv"), index=False)       # exactly what is plotted


plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT = 0.5, 150, 90
COLOUR_OF = dict(zip(SCENARIOS, COLOURS))                                       # each network keeps its colour
SCENARIOS = ["X_Y", "X_to_Y", "X_and_Y", "X_rep_Y", "X_and_Y_both_repress", "X_rep_Y_Y_to_X"]   # plotted order, networks 1-6
COLOURS = [COLOUR_OF[s] for s in SCENARIOS]
PAPER_LABELS = ["1", "2", "3", "4", "5", "6"]

# box colour: blue = median significantly positive, red = significantly negative, grey = not significant (|median z| <= 1.96); second direction dotted
ACTIVATION, REPRESSION, NOT_SIGNIFICANT = "#2c52a0", "#d03031", "#8C8C8C"
DIRECTION_NAMES = [r"X(t$_\mathregular{1}$)$\rightarrow$Y(t$_\mathregular{2}$)", r"Y(t$_\mathregular{1}$)$\rightarrow$X(t$_\mathregular{2}$)"]


FLIERPROPS = {"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": 0.5}  # outliers: open circles beyond 1.5 IQR


# %% Functions
def sign_colour(median, threshold):
    """Box colour: blue if the median is above the threshold, red if it is below -threshold, grey otherwise."""
    if median > threshold:
        return ACTIVATION
    if median < -threshold:
        return REPRESSION
    return NOT_SIGNIFICANT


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
def save_box_plot(fig, ax, path):
    """Axes BOX_AXES_H_PT high, PDF exactly BOX_WIDTH_PT wide (paper_analysis.plot_helpers.figure_style.save_box_plot)."""
    fs.save_box_plot(fig, ax, path, BOX_WIDTH_PT, BOX_AXES_H_PT)

PAPER_YLABELS = {"rho_dag": "twin\ncross-correlation $\\hat{\\rho}^{\\dagger}$"}
# significance used for the colour: |rho| > 1.96 / sqrt(N_cross - 1) (= |z_rho_dag| > 1.96)
SIGNIFICANCE = {"rho_dag_xy": ("rho_dag_xy", THRESHOLD), "rho_dag_yx": ("rho_dag_yx", THRESHOLD)}
for name, (columns, ylabel, pdf_name) in PLOTS.items():
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    ax.axhline(0, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    if name == "rho_dag":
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
