"""Mean cross-time correlation matrix of each causal_direction_inference scenario (rows A(t1), B(t1); columns A(t2), B(t2)).

Makes  : matrix_<scenario>.pdf for the six scenarios and matrix_colour_bar.pdf (one common scale; blue positive, red negative)
Input  : analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv (mean over the 100 systems) and
         twin_cross_correlation_z_scores_12k.csv in the same folder (number of cross pairs)
Output : final_plots/causal_direction_inference/12k_clones/, and the plotted values in plot_data/12k_clones/cross_time_correlation_matrix_<scenario>.csv
Colours: the diagonal (a gene with itself) is grey; a mean correlation below 1.96 / sqrt(N_cross - 1) is white.
Run    : python plot_cross_time_correlation_matrices.py [--data CSV] [--z-table CSV] [--out-dir DIR] [--plot-data-dir DIR] [--z-threshold 1.96]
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
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14})

# %% Settings
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]


# %% Functions
def make_reds_blues_colormap(vmin=-0.05, vmax=0.18):
    """Red - white - blue colormap with pure white at 0."""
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
cmap.set_bad(color="#D9D9D9")


import io
import re
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, MATRIX_PT = 0.5, 43
MATRIX_TOTAL_PT = 44.573  # PDF width = height incl. the ticks; the square is fitted to it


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


# each matrix = the square only (fitted so the PDF is MATRIX_TOTAL_PT incl. ticks), with small outward ticks (2 pt, 0.5 pt) at the cell centres on the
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
fs.save_checked(fig, os.path.join(args.out_dir, "matrix_colour_bar.pdf"))
print("matrix_colour_bar.pdf")
