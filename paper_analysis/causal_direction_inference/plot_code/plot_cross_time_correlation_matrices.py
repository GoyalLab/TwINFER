"""Mean 2 x 2 cross-time correlation matrices (rows A(t1), B(t1); columns A(t2), B(t2)), one PDF per scenario (causal_direction_inference).

Figure   : causal_direction_inference; matrix panels in the style of the old figure-3 matrices (red - white - blue, white = 0, self-correlations A(t1)-A(t2) and B(t1)-B(t2) (the diagonal) grey,
           black grid lines, vertical colour bar on the left, one common symmetric scale for all scenarios).
Input    : analysis_data/cross_time_correlation_matrices.csv (made by analysis_code/cross_time_correlation_matrix.py), mean over the 100 replicates.
Produces : matrix_<scenario>.pdf for A_B, A_to_B, A_rep_B, A_and_B_both_repress, A_rep_B_B_to_A, A_and_B.
Also saves the plotted matrices to plot_data/cross_time_correlation_matrix_<scenario>.csv.
[2026-11-17] Threshold: an off-diagonal cell whose mean correlation is below the p < 0.05 two-sided threshold of a Spearman correlation,
           |rho| < 1.96 / sqrt(N_cross - 1) (= |z_dag| < 1.96; N_cross = cross-group pairs from --z-table: 3000 at 6000 clones, 6000 at 12,000), is drawn white
           (value 0 in the colour map). The csv keeps the mean values (columns A_t2, B_t2) and adds the plotted values and the threshold.
Usage    : python plot_cross_time_correlation_matrices.py [--data CSV] [--z-table CSV] [--out-dir DIR] [--plot-data-dir DIR] [--z-threshold 1.96]
           12,000 clones: --data analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv
                          --z-table analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv --out-dir .../12k_clones --plot-data-dir .../12k_clones
"""
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

matplotlib.use("Agg")
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14})

SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
ROWS = [r"$\mathrm{A}(t_1)$", r"$\mathrm{B}(t_1)$"]
COLS = [r"$\mathrm{A}(t_2)$", r"$\mathrm{B}(t_2)$"]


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


project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
# ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "cross_time_correlation_matrices.csv"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "cross_time_correlation_matrices_12k.csv"))
# ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
# ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
# ap.add_argument("--z-table", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--z-table", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv"))    # [2026-11-17] for N_cross
ap.add_argument("--z-threshold", type=float, default=1.96)
ap.add_argument("--directed-data", default=None, help="[2026-11-19] directed_score_z_scores(_12k).csv for the directed-score matrices; default: next to --data")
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
    # matrices[s] = M   # [2026-11-17 replaced: cells below the p < 0.05 threshold are drawn white]
    threshold = args.z_threshold / np.sqrt(n_cross.loc[s, "min"] - 1)
    plotted = np.where(np.abs(M) < threshold, 0.0, M)  # NaN (diagonal) stays NaN
    matrices[s] = plotted
    # pd.DataFrame(M, index=["A_t1", "B_t1"], columns=["A_t2", "B_t2"]).to_csv(
    #     os.path.join(args.plot_data_dir, f"cross_time_correlation_matrix_{s}.csv"))
    table = pd.DataFrame(M, index=["A_t1", "B_t1"], columns=["A_t2", "B_t2"])
    table[["A_t2_plotted", "B_t2_plotted"]] = plotted
    table["threshold_abs_rho"], table["N_cross"] = threshold, n_cross.loc[s, "min"]
    table.to_csv(os.path.join(args.plot_data_dir, f"cross_time_correlation_matrix_{s}.csv"))

top = max(np.nanmax(np.abs(M)) for M in matrices.values())          # one symmetric scale for all scenarios
norm = TwoSlopeNorm(vmin=-top, vcenter=0.0, vmax=top)
cmap = make_reds_blues_colormap(-top, top)
cmap.set_bad(color="#D9D9D9")          # symmetric intensity (the old defaults, -0.05 to 0.18, made negative values look faint)
# [2026-11-17 replaced by the paper-style block at the end: 43 pt square, 0.5 pt lines, 8 pt text]
# for s, M in matrices.items():
#     fig = plt.figure(figsize=(5.5, 4))
#     gs = fig.add_gridspec(1, 2, width_ratios=[0.06, 0.94], wspace=0.35)
#     cbar_ax, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
#     sns.heatmap(M, ax=ax, cmap=cmap, norm=norm, vmin=-top, vmax=top, square=True, cbar=True, cbar_ax=cbar_ax,
#                 cbar_kws={"orientation": "vertical", "label": "cross-time correlation"}, linewidth=1, linecolor="black",
#                 xticklabels=COLS, yticklabels=ROWS)
#     for i, j in zip(*np.where(M == 0.0)):              # [2026-11-17] below threshold: exactly white (the colour map at 0 is only near-white)
#         ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="black", linewidth=1))
#     cbar_ax.yaxis.set_ticks_position("left")
#     cbar_ax.yaxis.set_label_position("left")
#     ax.tick_params(axis="y", rotation=0)
#     for a in (ax, cbar_ax):
#         a.set_facecolor("none")
#     fig.patch.set_alpha(0)
#     for artist in fig.findobj():
#         if hasattr(artist, "set_clip_on"):
#             artist.set_clip_on(False)
#     fig.savefig(os.path.join(args.out_dir, f"matrix_{s}.pdf"), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
#     plt.close(fig)
#     print(f"matrix_{s}.pdf")


# ================================================================================================================================
# [2026-11-17] PAPER STYLE (user): every plot its own PDF; Arial (X / A / B as text, only the arrow glyphs from Computer Modern), axis labels
# and tick numbers 8 pt, legend 6 pt (nothing below 6 pt, checked), every line 0.5 pt. Box plots: BOX_WIDTH_PT wide including all text
# (measured on the written PDF), axes BOX_AXES_H_PT high, legend above the axes. Matrices: the 2 x 2 square is MATRIX_PT.
# ================================================================================================================================
import io
import re
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT, MATRIX_PT = 0.5, 180, 90, 43
# PAPER_LABELS = ["A, B", r"A$\!\rightarrow\!$B", r"A$\!\dashv\!$B", "A$\\!\\dashv\\!$B\nB$\\!\\dashv\\!$A", "A$\\!\\dashv\\!$B\nB$\\!\\rightarrow\\!$A", "A$\\!\\rightarrow\\!$B\nB$\\!\\rightarrow\\!$A"]   # \! = less space around the arrows   # [2026-11-17 replaced (user): numbers 1-6 only, the network notation is added in the figure]
COLOURS = [None] * len(SCENARIOS)                                               # (matrices: no box colours; kept so the block below runs)
COLOUR_OF = dict(zip(SCENARIOS, COLOURS))                                       # each network keeps its colour
SCENARIOS = ["A_B", "A_to_B", "A_and_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A"]   # order of the user's notation 1-6
COLOURS = [COLOUR_OF[s] for s in SCENARIOS]
PAPER_LABELS = ["1", "2", "3", "4", "5", "6"]
DIRECTION_NAMES = [r"X(t$_\mathregular{1}$)$\rightarrow$Y(t$_\mathregular{2}$)", r"Y(t$_\mathregular{1}$)$\rightarrow$X(t$_\mathregular{2}$)"]


def paper_box(box, i, colour, dashed=False):
    """Unfilled box, whiskers, caps and median of box i in one colour, 0.5 pt (dashed for the second direction)."""
    box["boxes"][i].set_facecolor("none"); box["boxes"][i].set_edgecolor(colour); box["boxes"][i].set_linewidth(LINE_PT)
    if dashed:
        box["boxes"][i].set_linestyle("--")
    box["medians"][i].set_color(colour); box["medians"][i].set_linewidth(LINE_PT)
    for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
        line.set_color(colour); line.set_linewidth(LINE_PT)


def paper_axes(ax, ylabel):
    ax.set_facecolor("none")
    ax.set_xticks(range(1, len(PAPER_LABELS) + 1), PAPER_LABELS)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)


def direction_legend(ax, names=DIRECTION_NAMES):
    """Solid = first direction, dashed = second; one row above the axes."""
    handles = [Line2D([0], [0], color="black", linestyle=st, linewidth=LINE_PT) for st in ("-", "--")]
    ax.legend(handles, names, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, borderpad=0,
              handlelength=2.0, handletextpad=0.4, columnspacing=1.2)


def content_box(fig):
    """Crop box (inches): tight box joined with the axis labels, 1.5 pt above and below (the tight box can miss parts of long labels)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label)]
    box = Bbox.union([fig.get_tightbbox(renderer)] + [label.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()) for label in labels])
    return Bbox.from_extents(box.x0, box.y0 - 1.5 / 72, box.x1, box.y1 + 1.5 / 72)


def pdf_width(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches=content_box(fig), pad_inches=0, transparent=True)
    return float(re.search(rb"MediaBox \[ *0 0 ([\d.]+)", buffer.getvalue()).group(1))


def finish(fig, path):
    """Font-size check, no clips (Illustrator), save cropped to the content."""
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{path}: text smaller than 6 pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches=content_box(fig), pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def save_box_plot(fig, ax, path):
    """Axes BOX_AXES_H_PT high; the axes width is corrected until the written PDF is BOX_WIDTH_PT wide."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w = BOX_WIDTH_PT - 40.0
    for _ in range(30):
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, BOX_AXES_H_PT / 72 / fh])
        width = pdf_width(fig)
        if abs(width - BOX_WIDTH_PT) < 0.1:
            break
        w += BOX_WIDTH_PT - width
    finish(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} pt wide, axes {w:.1f} x {BOX_AXES_H_PT} pt")

PAPER_ROWS = [r"A(t$_\mathregular{1}$)", r"B(t$_\mathregular{1}$)"]
PAPER_COLS = [r"A(t$_\mathregular{2}$)", r"B(t$_\mathregular{2}$)"]
# [2026-11-19 replaced by the block below (user): square + small ticks only, no text, no colour bar; the colour bar is its own PDF]
# for s, M in matrices.items():
#     fig = plt.figure(figsize=(4, 4))
#     fig.patch.set_alpha(0)
#     ax = fig.add_axes([1.6 / 4, 1.2 / 4, MATRIX_PT / 72 / 4, MATRIX_PT / 72 / 4])          # the 2 x 2 square: MATRIX_PT x MATRIX_PT
#     cbar_ax = fig.add_axes([0.2 / 4, 1.2 / 4, 3 / 72 / 4, MATRIX_PT / 72 / 4])           # 3 pt wide colour bar, as high as the square; moved below
#     sns.heatmap(M, ax=ax, cmap=cmap, norm=norm, vmin=-top, vmax=top, square=True, cbar=True, cbar_ax=cbar_ax,
#                 cbar_kws={"orientation": "vertical", "label": "cross-time\ncorrelation"}, linewidth=LINE_PT, linecolor="black",
#                 xticklabels=PAPER_COLS, yticklabels=PAPER_ROWS)
#     for i, j in zip(*np.where(M == 0.0)):              # below threshold: exactly white
#         ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="black", linewidth=LINE_PT))
#     ax.set_position([1.6 / 4, 1.2 / 4, MATRIX_PT / 72 / 4, MATRIX_PT / 72 / 4])
#     ax.tick_params(axis="both", which="both", length=0, pad=2)
#     ax.tick_params(axis="y", rotation=0)
#     cbar_ax.yaxis.set_ticks_position("left"); cbar_ax.yaxis.set_label_position("left")
#     cbar_ax.tick_params(length=2, width=LINE_PT, pad=1.5)
#     ax.collections[0].colorbar.outline.set_linewidth(LINE_PT)
#     for a in (ax, cbar_ax):
#         a.set_facecolor("none")
#     for artist in fig.findobj():
#         if hasattr(artist, "set_clip_on"):
#             artist.set_clip_on(False)
#     fig.canvas.draw()                                   # colour bar 4 pt left of the row labels of the square
#     renderer = fig.canvas.get_renderer()
#     labels_left = min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels()) / fig.dpi
#     cbar_ax.set_position([(labels_left - 4 / 72 - 3 / 72) / 4, 1.2 / 4, 3 / 72 / 4, MATRIX_PT / 72 / 4])
#     finish(fig, os.path.join(args.out_dir, f"matrix_{s}.pdf"))
#     print(f"matrix_{s}.pdf: square {MATRIX_PT} pt")


MATRIX_TOTAL_PT = 44.573                                 # [2026-11-19] (user) PDF width = height incl. the ticks; the square is fitted to it


def save_exact(fig, path):
    """No clips; font check; saved cropped to the tight box with no padding (so the ticks set the PDF size)."""
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{path}: text smaller than 6 pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0, facecolor="none", edgecolor="none", transparent=True)


def tight_size(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches="tight", pad_inches=0, transparent=True)
    box = re.search(rb"MediaBox \[ *0 0 ([\d.]+) ([\d.]+)", buffer.getvalue())
    return float(box.group(1)), float(box.group(2))


# [2026-11-19] (user) each matrix = the square only (fitted so the PDF is MATRIX_TOTAL_PT incl. ticks), with small outward ticks (2 pt, 0.5 pt) at the cell centres on the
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
# [2026-11-19] (user) the same ticks-only 2 x 2 matrices for the directed score: top right = A(t1) -> B(t2) (xy), bottom left = B(t1) -> A(t2) (yx),
# diagonal grey. matrix_directed_score_<scenario>.pdf: mean sign(rho_cross) (|rho_cross| - |rho_s|) (T_xy / T_yx);
# matrix_z_directed_score_<scenario>.pdf: mean sign(rho_cross) * z_sw. A cell is white when the direction test is not significant
# (mean z_sw < --z-threshold, z_sw = (|rho_cross| - |rho_s|) / sandwich SD). Each set has one symmetric colour scale and its own colour bar PDF.
# Plotted values -> plot_data/directed_score_matrix_<scenario>.csv.
# ================================================================================================================================
directed_path = args.directed_data or os.path.join(os.path.dirname(args.data),
                                                   "directed_score_z_scores_12k.csv" if args.data.endswith("_12k.csv") else "directed_score_z_scores.csv")
directed = pd.read_csv(directed_path)
for d in ("xy", "yx"):
    # directed[f"z_sw_signed_{d}"] = np.sign(directed[f"r_{d}"]) * directed[f"z_sw_{d}"]      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
    directed[f"z_dir_signed_{d}"] = np.sign(directed[f"r_{d}"]) * directed[f"z_dir_{d}"]
# means = directed.groupby("scenario")[["T_xy", "T_yx", "z_sw_xy", "z_sw_yx", "z_sw_signed_xy", "z_sw_signed_yx"]].mean()      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
means = directed.groupby("scenario")[["T_xy", "T_yx", "z_dir_xy", "z_dir_yx", "z_dir_signed_xy", "z_dir_signed_yx"]].mean()


def directed_matrix(s, prefix):
    # """2 x 2: NaN diagonal, [0, 1] = xy, [1, 0] = yx; 0 (white) where mean z_sw < threshold."""      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
    """2 x 2: NaN diagonal, [0, 1] = xy, [1, 0] = yx; 0 (white) where mean z_dir < threshold."""
    M = np.full((2, 2), np.nan)
    for (i, j), d in (((0, 1), "xy"), ((1, 0), "yx")):
        # M[i, j] = means.loc[s, f"{prefix}_{d}"] if means.loc[s, f"z_sw_{d}"] >= args.z_threshold else 0.0      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
        M[i, j] = means.loc[s, f"{prefix}_{d}"] if means.loc[s, f"z_dir_{d}"] >= args.z_threshold else 0.0
    return M


def draw_ticks_only_matrix(M, cmap_, norm_, top_, path):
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
                            # ("z_sw_signed", "z_directed_score", "sign($\\hat{\\rho}^{\\dagger}$) $z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$")):      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
                            ("z_dir_signed", "z_directed_score", "sign($\\hat{\\rho}^{\\dagger}$) $z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$")):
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
        # significant = means.loc[s, f"z_sw_{d}"] >= args.z_threshold      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
        significant = means.loc[s, f"z_dir_{d}"] >= args.z_threshold
        # rows.append({"cell": cell, "mean_T": means.loc[s, f"T_{d}"], "mean_z_sw": means.loc[s, f"z_sw_{d}"],      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
        rows.append({"cell": cell, "mean_T": means.loc[s, f"T_{d}"], "mean_z_dir": means.loc[s, f"z_dir_{d}"],
                     # "mean_z_sw_signed": means.loc[s, f"z_sw_signed_{d}"], "significant": significant,      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
                     "mean_z_dir_signed": means.loc[s, f"z_dir_signed_{d}"], "significant": significant,
                     "T_plotted": means.loc[s, f"T_{d}"] if significant else 0.0,
                     # "z_sw_signed_plotted": means.loc[s, f"z_sw_signed_{d}"] if significant else 0.0, "z_threshold": args.z_threshold})      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
                     "z_dir_signed_plotted": means.loc[s, f"z_dir_signed_{d}"] if significant else 0.0, "z_threshold": args.z_threshold})
    pd.DataFrame(rows).to_csv(os.path.join(args.plot_data_dir, f"directed_score_matrix_{s}.csv"), index=False)
