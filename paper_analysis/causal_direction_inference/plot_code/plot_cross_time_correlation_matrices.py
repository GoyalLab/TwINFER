"""Mean 2 x 2 cross-time correlation matrices (rows A(t1), B(t1); columns A(t2), B(t2)), one PDF per scenario (causal_direction_inference).

Figure   : causal_direction_inference; matrix panels in the style of the old figure-3 matrices (red - white - blue, white = 0, self-correlations A(t1)-A(t2) and B(t1)-B(t2) (the diagonal) grey,
           black grid lines, vertical colour bar on the left, one common symmetric scale for all scenarios).
Input    : analysis_data/cross_time_correlation_matrices.csv (made by analysis_code/cross_time_correlation_matrix.py), mean over the 100 replicates.
Produces : matrix_<scenario>.pdf for A_B, A_to_B, A_rep_B, A_and_B_both_repress, A_rep_B_B_to_A, A_and_B.
Also saves the plotted matrices to plot_data/cross_time_correlation_matrix_<scenario>.csv.
Threshold: an off-diagonal cell whose mean correlation is below the p < 0.05 two-sided threshold of a Spearman correlation,
           |rho| < 1.96 / sqrt(N_cross - 1) (= |z_dag| < 1.96; N_cross = cross-group pairs from --z-table: 3000 at 6000 clones, 6000 at 12,000), is drawn white
           (value 0 in the colour map). The csv keeps the mean values (columns A_t2, B_t2) and adds the plotted values and the threshold.
Usage    : python plot_cross_time_correlation_matrices.py [--data CSV] [--z-table CSV] [--out-dir DIR] [--plot-data-dir DIR] [--z-threshold 1.96]
           12,000 clones: --data analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv
                          --z-table analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv --out-dir .../12k_clones --plot-data-dir .../12k_clones
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

matplotlib.use("Agg")
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box, pdf_width, save_checked
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14})

# %% Settings
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
ROWS = [r"$\mathrm{A}(t_1)$", r"$\mathrm{B}(t_1)$"]
COLS = [r"$\mathrm{A}(t_2)$", r"$\mathrm{B}(t_2)$"]


# %% Functions
def make_reds_blues_colormap(vmin=-0.05, vmax=0.18):
    """Red - white - blue colormap with pure white at 0 (the function of the old plot.ipynb; called with the symmetric data range)."""
    zero_position = max(0, (0 - vmin) / (vmax - vmin))
    n_total = 256
    n_reds = int(zero_position * n_total)
    n_blues = n_total - n_reds
    red_intensity = abs(vmin) / max(abs(vmin), abs(vmax))
    blue_intensity = abs(vmax) / max(abs(vmin), abs(vmax))
    reds = plt.cm.Reds(np.linspace(0.8 * red_intensity, 0, n_reds))
    blues = plt.cm.Blues(np.linspace(0, 0.8 * blue_intensity, n_blues))
    return LinearSegmentedColormap.from_list("RedsBlues", np.vstack((reds, np.ones((1, 4)), blues)))


# %% Run
project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "cross_time_correlation_matrices_12k.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
ap.add_argument("--z-table", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv"))  # for N_cross
ap.add_argument("--z-threshold", type=float, default=1.96)
ap.add_argument("--directed-data", default=None, help="directed_score_z_scores(_12k).csv for the directed-score matrices; default: next to --data")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

mean = pd.read_csv(args.data).groupby("scenario").mean(numeric_only=True)
n_cross = pd.read_csv(args.z_table).groupby("scenario").N_cross.agg(["min", "max"])
assert (n_cross["min"] == n_cross["max"]).all(), "N_cross differs between replicates"
matrices = {}
for s in SCENARIOS:
    m = mean.loc[s]
    M = np.array([[m.rho_AA_cross, m.rho_dag_xy],      # row A(t1): A(t2), B(t2)
                  [m.rho_dag_yx, m.rho_BB_cross]])     # row B(t1): A(t2), B(t2)
    np.fill_diagonal(M, np.nan)                        # self-correlations are drawn grey (their values stay in the analysis table)
    threshold = args.z_threshold / np.sqrt(n_cross.loc[s, "min"] - 1)
    plotted = np.where(np.abs(M) < threshold, 0.0, M)  # NaN (diagonal) stays NaN
    matrices[s] = plotted
    table = pd.DataFrame(M, index=["A_t1", "B_t1"], columns=["A_t2", "B_t2"])
    table[["A_t2_plotted", "B_t2_plotted"]] = plotted
    table["threshold_abs_rho"], table["N_cross"] = threshold, n_cross.loc[s, "min"]
    table.to_csv(os.path.join(args.plot_data_dir, f"cross_time_correlation_matrix_{s}.csv"))

top = max(np.nanmax(np.abs(M)) for M in matrices.values())          # one symmetric scale for all scenarios
norm = TwoSlopeNorm(vmin=-top, vcenter=0.0, vmax=top)
cmap = make_reds_blues_colormap(-top, top)
cmap.set_bad(color="#D9D9D9")          # symmetric intensity (the old defaults, -0.05 to 0.18, made negative values look faint)


# ================================================================================================================================
# PAPER STYLE (user): every plot its own PDF; Arial (X / A / B as text, only the arrow glyphs from Computer Modern), axis labels
# and tick numbers 8 pt, legend 6 pt (nothing below 6 pt, checked), every line 0.5 pt. Box plots: BOX_WIDTH_PT wide including all text
# (measured on the written PDF), axes BOX_AXES_H_PT high, legend above the axes. Matrices: the 2 x 2 square is MATRIX_PT.
# ================================================================================================================================
import io
import re
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT, MATRIX_PT = 0.5, 180, 90, 43
COLOURS = [None] * len(SCENARIOS)                                               # (matrices: no box colours; kept so the block below runs)
COLOUR_OF = dict(zip(SCENARIOS, COLOURS))                                       # each network keeps its colour
SCENARIOS = ["A_B", "A_to_B", "A_and_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A"]   # order of the user's notation 1-6
COLOURS = [COLOUR_OF[s] for s in SCENARIOS]
PAPER_LABELS = ["1", "2", "3", "4", "5", "6"]
DIRECTION_NAMES = [r"X(t$_\mathregular{1}$)$\rightarrow$Y(t$_\mathregular{2}$)", r"Y(t$_\mathregular{1}$)$\rightarrow$X(t$_\mathregular{2}$)"]


def paper_box(box, i, colour, dashed=False):
    """Unfilled box in one colour, LINE_PT thick (paper_analysis.plot_helpers.figure_style.paper_box)."""
    fs.paper_box(box, i, colour, dashed, line_pt=LINE_PT, dash="--", style_fliers=False)


def paper_axes(ax, ylabel):
    """Axes of the box-plot row (paper_analysis.plot_helpers.figure_style.style_box_axes)."""
    fs.style_box_axes(ax, ylabel, PAPER_LABELS)


def direction_legend(ax, names=DIRECTION_NAMES):
    """Solid = first direction, dashed = second; one row above the axes (paper_analysis.plot_helpers.figure_style.direction_legend)."""
    fs.direction_legend(ax, names, line_pt=LINE_PT, second="--")


finish = fs.save_checked


def save_box_plot(fig, ax, path):
    """Axes BOX_AXES_H_PT high, PDF exactly BOX_WIDTH_PT wide (paper_analysis.plot_helpers.figure_style.save_box_plot)."""
    fs.save_box_plot(fig, ax, path, BOX_WIDTH_PT, BOX_AXES_H_PT)

PAPER_ROWS = [r"A(t$_\mathregular{1}$)", r"B(t$_\mathregular{1}$)"]
PAPER_COLS = [r"A(t$_\mathregular{2}$)", r"B(t$_\mathregular{2}$)"]


MATRIX_TOTAL_PT = 44.573  # (user) PDF width = height incl. the ticks; the square is fitted to it


def save_exact(fig, path):
    """No clips; font check; saved cropped to the tight box with no padding (so the ticks set the PDF size)."""
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{path}: text smaller than 6 pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0, facecolor="none", edgecolor="none", transparent=True)


def tight_size(fig):
    """Width and height in points of the PDF that ``fig`` would be saved as with a tight bounding box."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches="tight", pad_inches=0, transparent=True)
    box = re.search(rb"MediaBox \[ *0 0 ([\d.]+) ([\d.]+)", buffer.getvalue())
    return float(box.group(1)), float(box.group(2))


# (user) each matrix = the square only (fitted so the PDF is MATRIX_TOTAL_PT incl. ticks), with small outward ticks (2 pt, 0.5 pt) at the cell centres on the
# left and bottom, no tick labels, no colour bar, no text. The common colour bar (same scale for all scenarios) -> matrix_colour_bar.pdf.
for s, M in matrices.items():
    fig = plt.figure(figsize=(2, 2))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.5 / 2, 0.5 / 2, MATRIX_PT / 72 / 2, MATRIX_PT / 72 / 2])
    sns.heatmap(M, ax=ax, cmap=cmap, norm=norm, vmin=-top, vmax=top, square=True, cbar=False, linewidth=LINE_PT, linecolor="black",
                xticklabels=False, yticklabels=False)
    for i, j in zip(*np.where(M == 0.0)):              # below threshold: exactly white
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="black", linewidth=LINE_PT))
    ax.set_position([0.5 / 2, 0.5 / 2, MATRIX_PT / 72 / 2, MATRIX_PT / 72 / 2])
    ax.set_xticks([0.5, 1.5], ["", ""]); ax.set_yticks([0.5, 1.5], ["", ""])
    ax.tick_params(axis="both", which="both", direction="out", length=2, width=LINE_PT, left=True, bottom=True, top=False, right=False)
    for side in ("left", "bottom", "top", "right"):    # outer frame 0.5 pt, same as the grid lines
        ax.spines[side].set_visible(True); ax.spines[side].set_linewidth(LINE_PT)
    ax.set_facecolor("none")
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    side = MATRIX_PT
    for _ in range(30):                                  # square side corrected until the PDF is MATRIX_TOTAL_PT wide
        ax.set_position([0.5 / 2, 0.5 / 2, side / 72 / 2, side / 72 / 2])
        width, height = tight_size(fig)
        if abs(width - MATRIX_TOTAL_PT) < 0.002:
            break
        side += MATRIX_TOTAL_PT - width
    save_exact(fig, os.path.join(args.out_dir, f"matrix_{s}.pdf"))
    plt.close(fig)
    print(f"matrix_{s}.pdf: {width:.3f} x {height:.3f} pt (square {side:.3f} pt + ticks), ticks only")

fig = plt.figure(figsize=(2, 2))                       # the common colour bar, as high as a square
fig.patch.set_alpha(0)
cbar_ax = fig.add_axes([1.0 / 2, 0.5 / 2, 3 / 72 / 2, side / 72 / 2])
colour_bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, orientation="vertical")
colour_bar.set_label("cross-time\ncorrelation"); colour_bar.outline.set_linewidth(LINE_PT)
cbar_ax.yaxis.set_ticks_position("left"); cbar_ax.yaxis.set_label_position("left")
cbar_ax.tick_params(length=2, width=LINE_PT, pad=1.5)
finish(fig, os.path.join(args.out_dir, "matrix_colour_bar.pdf"))
print("matrix_colour_bar.pdf")


# ================================================================================================================================
# (user) the same ticks-only 2 x 2 matrices for the directed score: top right = A(t1) -> B(t2) (xy), bottom left = B(t1) -> A(t2) (yx),
# diagonal grey. matrix_directed_score_<scenario>.pdf: mean sign(rho_cross) (|rho_cross| - |rho_s|) (T_xy / T_yx);
# matrix_z_directed_score_<scenario>.pdf: mean sign(rho_cross) * z_rho_dag_minus_rho_s. A cell is white when the direction test is not significant
# (mean z_rho_dag_minus_rho_s < --z-threshold, z_rho_dag_minus_rho_s = (|rho_cross| - |rho_s|) / its jackknife standard error). Each set has one symmetric colour scale and its own colour bar PDF.
# Plotted values -> plot_data/directed_score_matrix_<scenario>.csv.
# ================================================================================================================================
directed_path = args.directed_data or os.path.join(os.path.dirname(args.data),
                                                   "directed_score_z_scores_12k.csv" if args.data.endswith("_12k.csv") else "directed_score_z_scores.csv")
directed = pd.read_csv(directed_path)
for d in ("xy", "yx"):
    directed[f"z_rho_dag_minus_rho_s_signed_{d}"] = np.sign(directed[f"r_{d}"]) * directed[f"z_rho_dag_minus_rho_s_{d}"]
means = directed.groupby("scenario")[["T_xy", "T_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx", "z_rho_dag_minus_rho_s_signed_xy", "z_rho_dag_minus_rho_s_signed_yx"]].mean()


def directed_matrix(s, prefix):
    """2 x 2: NaN diagonal, [0, 1] = xy, [1, 0] = yx; 0 (white) where mean z_rho_dag_minus_rho_s < threshold."""
    M = np.full((2, 2), np.nan)
    for (i, j), d in (((0, 1), "xy"), ((1, 0), "yx")):
        M[i, j] = means.loc[s, f"{prefix}_{d}"] if means.loc[s, f"z_rho_dag_minus_rho_s_{d}"] >= args.z_threshold else 0.0
    return M


def draw_ticks_only_matrix(M, cmap_, norm_, top_, path):
    """Draw a 2 x 2 correlation matrix as a heat map with black cell borders and tick marks only (no labels), white where the entry is 0, and save it to ``path``."""
    fig = plt.figure(figsize=(2, 2))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.5 / 2, 0.5 / 2, MATRIX_PT / 72 / 2, MATRIX_PT / 72 / 2])
    sns.heatmap(M, ax=ax, cmap=cmap_, norm=norm_, vmin=-top_, vmax=top_, square=True, cbar=False, linewidth=LINE_PT, linecolor="black",
                xticklabels=False, yticklabels=False)
    for i, j in zip(*np.where(M == 0.0)):
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="black", linewidth=LINE_PT))
    ax.set_xticks([0.5, 1.5], ["", ""]); ax.set_yticks([0.5, 1.5], ["", ""])
    ax.tick_params(axis="both", which="both", direction="out", length=2, width=LINE_PT, left=True, bottom=True, top=False, right=False)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(True); ax.spines[side].set_linewidth(LINE_PT)
    ax.set_facecolor("none")
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    side_ = MATRIX_PT
    for _ in range(30):
        ax.set_position([0.5 / 2, 0.5 / 2, side_ / 72 / 2, side_ / 72 / 2])
        width_, height_ = tight_size(fig)
        if abs(width_ - MATRIX_TOTAL_PT) < 0.002:
            break
        side_ += MATRIX_TOTAL_PT - width_
    save_exact(fig, path)
    plt.close(fig)
    print(f"{os.path.basename(path)}: {width_:.3f} x {height_:.3f} pt")
    return side_


def draw_colour_bar(cmap_, norm_, label, side_, path):
    """Draw a vertical colour bar of height ``side_`` points with its label on the left and save it to ``path``."""
    fig = plt.figure(figsize=(2, 2))
    fig.patch.set_alpha(0)
    cbar_ax_ = fig.add_axes([1.0 / 2, 0.5 / 2, 3 / 72 / 2, side_ / 72 / 2])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm_, cmap=cmap_), cax=cbar_ax_, orientation="vertical")
    bar.set_label(label); bar.outline.set_linewidth(LINE_PT)
    cbar_ax_.yaxis.set_ticks_position("left"); cbar_ax_.yaxis.set_label_position("left")
    cbar_ax_.tick_params(length=2, width=LINE_PT, pad=1.5)
    finish(fig, path)
    print(os.path.basename(path))


for prefix, name, label in (("T", "directed_score", "sign($\\hat{\\rho}^{\\dagger}$)\n($|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$)"),
                            ("z_rho_dag_minus_rho_s_signed", "z_directed_score", "sign($\\hat{\\rho}^{\\dagger}$) $z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$")):
    mats = {s: directed_matrix(s, prefix) for s in SCENARIOS}
    top_d = max(np.nanmax(np.abs(M)) for M in mats.values())           # one symmetric scale per set
    norm_d = TwoSlopeNorm(vmin=-top_d, vcenter=0.0, vmax=top_d)
    cmap_d = make_reds_blues_colormap(-top_d, top_d)
    cmap_d.set_bad(color="#D9D9D9")
    for s, M in mats.items():
        side_d = draw_ticks_only_matrix(M, cmap_d, norm_d, top_d, os.path.join(args.out_dir, f"matrix_{name}_{s}.pdf"))
    draw_colour_bar(cmap_d, norm_d, label, side_d, os.path.join(args.out_dir, f"matrix_{name}_colour_bar.pdf"))
for s in SCENARIOS:                                                      # plotted values
    rows = []
    for d, cell in (("xy", "A_t1 -> B_t2"), ("yx", "B_t1 -> A_t2")):
        significant = means.loc[s, f"z_rho_dag_minus_rho_s_{d}"] >= args.z_threshold
        rows.append({"cell": cell, "mean_T": means.loc[s, f"T_{d}"], "mean_z_rho_dag_minus_rho_s": means.loc[s, f"z_rho_dag_minus_rho_s_{d}"],
                     "mean_z_rho_dag_minus_rho_s_signed": means.loc[s, f"z_rho_dag_minus_rho_s_signed_{d}"], "significant": significant,
                     "T_plotted": means.loc[s, f"T_{d}"] if significant else 0.0,
                     "z_rho_dag_minus_rho_s_signed_plotted": means.loc[s, f"z_rho_dag_minus_rho_s_signed_{d}"] if significant else 0.0, "z_threshold": args.z_threshold})
    pd.DataFrame(rows).to_csv(os.path.join(args.plot_data_dir, f"directed_score_matrix_{s}.csv"), index=False)
