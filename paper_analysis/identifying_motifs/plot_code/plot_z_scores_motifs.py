"""Box plots of the twin z-scores and the cross-time z-scores for the three triplet motifs (fan-out, feed-forward loop, regulated mutual).

Figure   : identifying_motifs. One box per motif and gene pair (1-2, 1-3, 2-3), 100 replicates; one colour per motif.
Produces : z_rho_t2.pdf, z_rho_s_t2.pdf, z_rho_delta_t2.pdf  (twin statistics at t2 = 20 h),
           z_dagger.pdf  (cross-time z-scores: solid boxes z_dag_xy = X(t1) vs Y(t2), dashed boxes z_dag_yx = Y(t1) vs X(t2), X before Y in the pair label).
Input    : analysis_data/twin_cross_correlation_z_scores_motifs.csv (made by analysis_code/twin_cross_correlation_z_scores_motifs.py). No analysis is done here.
Also saves the exact plotted values to plot_data/<variant>/z_scores_motifs_plot_data.csv (long format: motif, gene_pair, rep, statistic, value).
Y axes   : z_rho and z_rho_s share the same y-axis limits.
Style    : same as causal_direction_inference (Illustrator-editable: Arial, cm math, fonttype 42, no clips/masks, transparent PDF), unfilled boxes without
           outliers, dashed lines at +-1.96.

All clones: --all-clones reads analysis_data/twin_z_scores_motifs_all_clones.csv (all 6000 twin pairs at t2) and draws only z_rho, z_rho_s, z_rho_Delta
           into DIR (default final_plots/identifying_motifs/6k_all_clones; for the 12,000-clone version pass --data twin_z_scores_motifs_all_clones_12k.csv and the 12k_all_clones folders).
Variant folders: 6k_clones, 12k_clones, 6k_all_clones, 12k_all_clones under final_plots/identifying_motifs and final_figure_data/identifying_motifs/plot_data; default is 6k_clones (6k_all_clones with --all-clones).

Usage    : python plot_z_scores_motifs.py [--all-clones] [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
# %% Imports
import sys
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box, pdf_width, save_checked
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

# %% Settings
THRESHOLD = 1.96                                  # dashed lines at +-THRESHOLD
MOTIFS = ["fan_out", "feed_forward", "mutual_regulation"]
MOTIF_NAMES = ["Fan-out", "Feed-forward loop", "Regulated mutual"]
COLOURS = ["#2a6fb0", "#ee8d39", "#7b4fa3"]
PAIRS = [("gene_1_mRNA", "gene_2_mRNA"), ("gene_1_mRNA", "gene_3_mRNA"), ("gene_2_mRNA", "gene_3_mRNA")]
PAIR_LABELS = [r"$1,\ 2$", r"$1,\ 3$", r"$2,\ 3$"]
# plot name -> (columns drawn, y label, pdf name); two columns = solid (first) and dashed (second) boxes
PLOTS = {"z_rho": (["z_rho_tb"], r"$z$-score of expression correlation $z_\rho$", "z_rho_t2.pdf"),
         "z_rho_s": (["z_rho_s_tb"], r"$z$-score of twin-shared correlation $z_{\rho_s}$", "z_rho_s_t2.pdf"),
         "z_rho_Delta": (["z_rho_Delta_tb"], r"$z$-score of twin-difference correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_t2.pdf"),
         "z_dagger": (["z_dag_xy", "z_dag_yx"], r"$z$-score of cross-time correlation $z_{\rho^\dagger}$", "z_dagger.pdf")}
SHARED_YLIM = ("z_rho", "z_rho_s")                  # statistics drawn with the same y-axis limits

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "identifying_motifs")
ap = argparse.ArgumentParser()
ap.add_argument("--all-clones", action="store_true")
ap.add_argument("--data", default=None)
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "identifying_motifs", "6k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))
args = ap.parse_args()
SUFFIX, TAG = "_tb", ""
if args.all_clones:                               # all 6000 twin pairs at t2: single-time-point table has no suffix
    SUFFIX, TAG = "", ""
    PLOTS = {k: ([c.replace("_tb", "") for c in cols], yl, pn) for k, (cols, yl, pn) in PLOTS.items() if k != "z_dagger"}
    if args.out_dir.endswith("6k_clones"):          # default folders -> the all-clones variant
        args.out_dir = args.out_dir[:-len("6k_clones")] + "6k_all_clones"
    if args.plot_data_dir.endswith("6k_clones"):
        args.plot_data_dir = args.plot_data_dir[:-len("6k_clones")] + "6k_all_clones"
args.data = args.data or os.path.join(figure_data, "analysis_data", "twin_z_scores_motifs_all_clones.csv" if args.all_clones else "twin_cross_correlation_z_scores_motifs.csv")
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
data["gene_pair"] = data["gene_x"].str.extract(r"gene_(\d)")[0] + "," + data["gene_y"].str.extract(r"gene_(\d)")[0]
used = sorted({c for columns, _, _ in PLOTS.values() for c in columns})
long = data.melt(id_vars=["motif", "gene_pair", "rep"], value_vars=used, var_name="statistic", value_name="value")
long.to_csv(os.path.join(args.plot_data_dir, f"z_scores_motifs{TAG}_plot_data.csv"), index=False)        # exactly what is plotted

#     box["boxes"][i].set_facecolor("none")
#     box["boxes"][i].set_edgecolor(colour)
#     box["boxes"][i].set_linewidth(2)
#         box["boxes"][i].set_linestyle("--")
#     box["medians"][i].set_color(colour)
#     box["medians"][i].set_linewidth(2)


# # box position: motifs are groups of three pairs with a gap between the groups
# # (user) direction-and-sign plot: boxes coloured by the TRUE edge, not by significance: blue = activation edge, red = repression edge,
# grey = no edge in that direction. xy of the pair (gene_x, gene_y) = gene_x(t1) -> gene_y(t2). The wiring is read from the connectivity matrices
# the motifs were simulated with (rows = regulator, columns = target; final_figure_data/identifying_motifs/input_folder/connectivity_matrix_<motif>.txt).
import numpy as np
TRUE_EDGE_PLOTS = {"z_rho_Delta", "z_dagger", "z_rho_dag_minus_rho_s", "z_rho_dag_minus_rho_s_signed"}   # z_rho_Delta (one box per pair): edge in either direction
CONNECTIVITY_DIR = pathlib.Path(__file__).resolve().parents[5] / "final_figure_data" / "identifying_motifs" / "input_folder"
WIRING = {m: np.loadtxt(CONNECTIVITY_DIR / f"connectivity_matrix_{m}.txt", delimiter=",") for m in MOTIFS}
gene_index = lambda gene: int(gene.split("_")[1]) - 1                  # gene_2_mRNA -> 1


# %% Functions
def true_edge_colour(m, q, direction):
    """Colour of the true edge between the pair ``q`` in motif ``m`` (direction xy, yx or either): activation, repression or not significant."""
    x, y = gene_index(PAIRS[q][0]), gene_index(PAIRS[q][1])
    A = WIRING[MOTIFS[m]]
    w = A[x, y] if direction == "xy" else A[y, x] if direction == "yx" else (A[x, y] if A[x, y] != 0 else A[y, x])
    return ACTIVATION if w > 0 else (REPRESSION if w < 0 else NOT_SIGNIFICANT)

# %% Run
# (user) genes renamed for the paper: gene 1 = Z, gene 2 = X, gene 3 = Y. Each true edge has its own colour (regulator, target -> colour),
# used for every box of that direction in EDGE_COLOUR_PLOTS (grey = no edge in that direction); z_rho and z_rho_s boxes neutral (NEUTRAL_PLOTS).
GENE_NAMES = {1: "Z", 2: "X", 3: "Y"}
PAIR_LABELS_ZXY = [f"{GENE_NAMES[gene_index(a) + 1]},{GENE_NAMES[gene_index(b) + 1]}" for a, b in PAIRS]   # Z,X / Z,Y / X,Y
EDGE_COLOURS = {(0, 1): "#0274b3", (0, 2): "#e6a025", (1, 2): "#d26127", (2, 1): "#029d74"}   # Z->X, Z->Y, X->Y, Y->X
NO_EDGE_COLOUR, NEUTRAL_COLOUR = "#8C8C8C", "#000000"
EDGE_COLOUR_PLOTS = {"z_dagger", "z_rho_dag_minus_rho_s", "z_rho_dag_minus_rho_s_signed"}
NEUTRAL_PLOTS = set()
SYMMETRIC_PLOTS = {"z_rho", "z_rho_s"}              # one box for Z,X (Z->X colour) and Z,Y (Z->Y colour), two identical boxes for X,Y (X->Y, Y->X colours)
NO_LEGEND_PLOTS = {"z_dagger", "z_rho_dag_minus_rho_s", "z_rho_dag_minus_rho_s_signed"}          # (user) no direction legend: solid = first gene of the pair at t1, dotted = reverse


ONE_WAY_PAIRS = {0, 1}  # (user) pairs Z,X and Z,Y: only the Z -> X / Z -> Y direction is drawn


def direction_colour(m, q, direction):
    """(user) colour of the direction regulator -> target itself (Z->X, Z->Y, X->Y, Y->X), also where the motif has no such edge."""
    x, y = gene_index(PAIRS[q][0]), gene_index(PAIRS[q][1])
    return EDGE_COLOURS.get((x, y) if direction == "xy" else (y, x), NO_EDGE_COLOUR)


def edge_colour(m, q, direction):
    """Colour of the edge regulator -> target of this direction ("xy" = gene_x(t1) -> gene_y(t2)), grey when the motif has no such edge."""
    x, y = gene_index(PAIRS[q][0]), gene_index(PAIRS[q][1])
    regulator, target = (x, y) if direction == "xy" else (y, x)
    return EDGE_COLOURS.get((regulator, target), NO_EDGE_COLOUR) if WIRING[MOTIFS[m]][regulator, target] != 0 else NO_EDGE_COLOUR


cells = [(m, p) for m in range(len(MOTIFS)) for p in range(len(PAIRS))]

# # z_rho and z_rho_s are drawn on the same y-axis limits (the union of the two automatic ranges)


# ================================================================================================================================
# PAPER STYLE (user): every plot its own PDF; Arial (X / A / B as text, only the arrow glyphs from Computer Modern), axis labels
# and tick numbers 8 pt, legend 6 pt (nothing below 6 pt, checked), every line 0.5 pt. Box plots: BOX_WIDTH_PT wide including all text
# (measured on the written PDF), axes BOX_AXES_H_PT high, legend above the axes. Matrices: the 2 x 2 square is MATRIX_PT.
# ================================================================================================================================
import io
import re
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT, MATRIX_PT = 0.5, 220, 110, 43
PAPER_MOTIF_NAMES = ["Fan-out", "Feed-forward\nloop", "Regulated\nmutual"]  # two lines: one line overlaps at 220 pt
PAPER_LABELS = ["A, B", r"A$\rightarrow$B", r"A$\dashv$B", "A$\\dashv$B\nB$\\dashv$A", "A$\\dashv$B\nB$\\rightarrow$A", "A$\\rightarrow$B\nB$\\rightarrow$A"]
DIRECTION_NAMES = [r"X(t$_\mathregular{1}$)$\rightarrow$Y(t$_\mathregular{2}$)", r"Y(t$_\mathregular{1}$)$\rightarrow$X(t$_\mathregular{2}$)"]


FLIERPROPS = {"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": 0.5}  # outliers: open circles beyond 1.5 IQR


def paper_box(box, i, colour, dashed=False):
    """Unfilled box in one colour, LINE_PT thick (paper_analysis.plot_helpers.figure_style.paper_box)."""
    fs.paper_box(box, i, colour, dashed, line_pt=LINE_PT)


def paper_axes(ax, ylabel):
    """Axes of the box-plot row (paper_analysis.plot_helpers.figure_style.style_box_axes)."""
    fs.style_box_axes(ax, ylabel, PAPER_LABELS)


def direction_legend(ax, names=DIRECTION_NAMES):
    """Solid = first direction, dotted = second; one row above the axes (paper_analysis.plot_helpers.figure_style.direction_legend)."""
    fs.direction_legend(ax, names, line_pt=LINE_PT)


finish = fs.save_checked


#     """Axes BOX_AXES_H_PT high; the axes width is corrected until the written PDF is BOX_WIDTH_PT wide."""


BOX_TOTAL_H_PT = 110  # (user) total PDF height incl. all text (None = axes BOX_AXES_H_PT high)


def pdf_size(fig):
    """Width and height in points of the PDF that ``fig`` would be saved as (cropped to its content)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches=content_box(fig), pad_inches=0, transparent=True)
    box = re.search(rb"MediaBox \[ *0 0 ([\d.]+) ([\d.]+)", buffer.getvalue())
    return float(box.group(1)), float(box.group(2))


def save_box_plot(fig, ax, path):
    """Axes width (and, with BOX_TOTAL_H_PT, height) corrected until the written PDF is BOX_WIDTH_PT wide (and BOX_TOTAL_H_PT high)."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w, h = BOX_WIDTH_PT - 40.0, (BOX_TOTAL_H_PT - 30.0) if BOX_TOTAL_H_PT else BOX_AXES_H_PT
    for _ in range(40):
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, h / 72 / fh])
        width, height = pdf_size(fig)
        if abs(width - BOX_WIDTH_PT) < 0.1 and (not BOX_TOTAL_H_PT or abs(height - BOX_TOTAL_H_PT) < 0.1):
            break
        w += BOX_WIDTH_PT - width
        if BOX_TOTAL_H_PT:
            h += BOX_TOTAL_H_PT - height
    finish(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} x {height:.2f} pt, axes {w:.1f} x {h:.1f} pt")

import numpy as np
# Box colour as in causal_direction_inference: blue = median significantly positive, red = significantly negative, grey = not significant (|median z| <= 1.96); second direction dotted.
ACTIVATION, REPRESSION, NOT_SIGNIFICANT = "#2c52a0", "#d03031", "#8C8C8C"
sign_colour = lambda median: ACTIVATION if median > THRESHOLD else (REPRESSION if median < -THRESHOLD else NOT_SIGNIFICANT)
PAPER_PLOTS = {"z_rho": (["z_rho_tb"], "$z$-score of expression\ncorrelation $z_\\rho$", "z_rho_t2.pdf"),
               "z_rho_s": (["z_rho_s_tb"], "$z$-score of twin-shared\ncorrelation $z_{\\rho_s}$", "z_rho_s_t2.pdf"),
               "z_rho_Delta": (["z_rho_Delta_tb"], "$z$-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$", "z_rho_delta_t2.pdf"),
               "z_dagger": (["z_dag_xy", "z_dag_yx"], "$z$-score of cross-time\ncorrelation $z_{\\rho^\\dagger}$", "z_dagger.pdf")}
if args.all_clones:
    PAPER_PLOTS = {k: ([c.replace("_tb", "") for c in v[0]], v[1], v[2]) for k, v in PAPER_PLOTS.items() if k != "z_dagger"}
if "z_rho_dag_minus_rho_s_xy" in data:                                   # direction test (z_rho_dag_minus_rho_s of |rho_cross| - |rho_s|) and the same z with the sign of rho_cross
    for d in ("xy", "yx"):
        data[f"z_rho_dag_minus_rho_s_signed_{d}"] = np.sign(data[f"rho_dag_{d}"]) * data[f"z_rho_dag_minus_rho_s_{d}"]
    PAPER_PLOTS["z_rho_dag_minus_rho_s"] = (["z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"], "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$", "z_rho_cross_minus_rho_s.pdf")
    PAPER_PLOTS["z_rho_dag_minus_rho_s_signed"] = (["z_rho_dag_minus_rho_s_signed_xy", "z_rho_dag_minus_rho_s_signed_yx"], "direction and sign:\n$\\mathrm{sign}(\\hat{\\rho}^{\\dagger})\\;z(|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|)$", "z_direction_and_sign.pdf")
    data.melt(id_vars=["motif", "gene_pair", "rep"], value_vars=["z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx", "z_rho_dag_minus_rho_s_signed_xy", "z_rho_dag_minus_rho_s_signed_yx"], var_name="statistic", value_name="value").to_csv(
        os.path.join(args.plot_data_dir, "z_direction_motifs_plot_data.csv"), index=False)
# (user) the raw correlations at t2 as well: rho_t2.pdf, rho_s_t2.pdf, rho_delta_t2.pdf (same style; dashed line at 0 instead of +-1.96).
# Colours as in the z plots: rho and rho_s by the significance of their z-score (median z_rho_tb / z_rho_s_tb), rho_Delta by the true edge.
RAW_PLOTS = {}
if not args.all_clones:
    RAW_PLOTS = {"rho": (["rho_tb"], "expression correlation $\\hat{\\rho}$", "rho_t2.pdf", "z_rho_tb"),
                 "rho_s": (["rho_s_tb"], "twin-shared\ncorrelation $\\hat{\\rho}_s$", "rho_s_t2.pdf", "z_rho_s_tb"),
                 "rho_Delta": (["rho_Delta_tb"], "twin-difference\ncorrelation $\\hat{\\rho}_\\Delta$", "rho_delta_t2.pdf", None)}
    PAPER_PLOTS.update({k: v[:3] for k, v in RAW_PLOTS.items()})
    TRUE_EDGE_PLOTS = TRUE_EDGE_PLOTS | {"rho_Delta"}
    data.melt(id_vars=["motif", "gene_pair", "rep"], value_vars=["rho_tb", "rho_s_tb", "rho_Delta_tb"], var_name="statistic", value_name="value").to_csv(
        os.path.join(args.plot_data_dir, "rho_motifs_plot_data.csv"), index=False)
SHARED_YLIM_RAW = ("rho", "rho_s")                    # same y-axis limits, as z_rho / z_rho_s
cells = [(m, p) for m in range(len(MOTIFS)) for p in range(len(PAIRS))]
positions = [1 + 3.6 * m + 1.2 * p for m, p in cells]
figures = []
for name, (columns, ylabel, pdf_name) in PAPER_PLOTS.items():
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    for y in ((0,) if name in RAW_PLOTS else (THRESHOLD, -THRESHOLD)):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    if name in SYMMETRIC_PLOTS:  # (user) z_rho / z_rho_s: the same values drawn as both directions
        columns = columns * 2
    for k, column in enumerate(columns):
        shift = 0 if len(columns) == 1 else (-0.24 if k == 0 else 0.24)
        # (user) direction plots: Z,X and Z,Y show only Z->X / Z->Y (centred), no reverse box; `draw` = the cells drawn for this column
        one_way = name in (EDGE_COLOUR_PLOTS | SYMMETRIC_PLOTS) and len(columns) == 2
        draw = [i for i, (m, q) in enumerate(cells) if not (one_way and k == 1 and q in ONE_WAY_PAIRS)]
        values = [data.loc[(data.motif == MOTIFS[m]) & (data.gene_x == PAIRS[q][0]) & (data.gene_y == PAIRS[q][1]), column].dropna().values for m, q in cells]
        box_positions = [positions[i] + (0 if one_way and cells[i][1] in ONE_WAY_PAIRS else shift) for i in draw]
        values = [values[i] for i in draw]
        box = ax.boxplot(values, positions=box_positions, patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.38 if len(columns) == 2 else 0.6)
        for j, v in enumerate(values):
            i = draw[j]                                                          # cell index (motif, pair); j = box index
            colour = true_edge_colour(*cells[i], ("xy", "yx")[k] if len(columns) == 2 else None) if name in TRUE_EDGE_PLOTS else sign_colour(np.median(v))
            if name in RAW_PLOTS and RAW_PLOTS[name][3]:  # raw rho / rho_s: colour from the median of their z-score
                m_, q_ = cells[i]
                z_ = data.loc[(data.motif == MOTIFS[m_]) & (data.gene_x == PAIRS[q_][0]) & (data.gene_y == PAIRS[q_][1]), RAW_PLOTS[name][3]].dropna().values
                colour = sign_colour(np.median(z_))
            if name in EDGE_COLOUR_PLOTS or name in SYMMETRIC_PLOTS:  # (user) one colour per direction, whether or not the motif has that edge
                colour = direction_colour(*cells[i], ("xy", "yx")[k])
            elif name in NEUTRAL_PLOTS:
                colour = NEUTRAL_COLOUR
            paper_box(box, j, colour, dashed=(k == 1 and name not in EDGE_COLOUR_PLOTS | SYMMETRIC_PLOTS))
    if len(columns) == 2 and name not in NO_LEGEND_PLOTS | SYMMETRIC_PLOTS:  # no legend on the symmetric z_rho / z_rho_s either
        direction_legend(ax)
    ax.set_facecolor("none")
    ax.set_xticks(positions, PAIR_LABELS_ZXY * len(MOTIFS))
    ax.set_xlim(positions[0] - 0.8, positions[-1] + 0.8)
    for m, motif_name in enumerate(MOTIF_NAMES):
        ax.annotate(PAPER_MOTIF_NAMES[m], (1 + 3.6 * m + 1.2, 0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points", ha="center", va="top", fontsize=8, annotation_clip=False, linespacing=1.0)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
    figures.append((name, fig, ax, pdf_name))
shared = [ax.get_ylim() for name, fig, ax, pdf_name in figures if name in SHARED_YLIM]
shared_raw = [ax.get_ylim() for name, fig, ax, pdf_name in figures if name in SHARED_YLIM_RAW]
for name, fig, ax, pdf_name in figures:
    if name in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
    if name in SHARED_YLIM_RAW:
        ax.set_ylim(min(lo for lo, hi in shared_raw), max(hi for lo, hi in shared_raw))
    save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name))


# ================================================================================================================================
# (user) X,Y only, one plot: z_rho (dashed boxes) and the direction-and-sign z, sign(rho_dag) z(|rho_dag| - |rho_s|) (solid boxes),
# for the three motifs. Per motif two directions, each in its direction colour (X->Y orange, Y->X green, as in z_rho_t2.pdf / z_direction_and_sign.pdf):
# z_rho (dashed, symmetric: the same values in both directions) next to the direction z of that direction (solid). Same size and style as the other box plots.
# Output: z_rho_and_direction_XY.pdf ; plot data z_rho_and_direction_XY_plot_data.csv (motif, direction, statistic, rep, value).
# ================================================================================================================================
XY = 2                                                                            # index of the pair (gene_2, gene_3) = X,Y in PAIRS
XY_DIRECTIONS = [("xy", r"X$\rightarrow$Y"), ("yx", r"Y$\rightarrow$X")]
XY_DASHES = (2.5, 1.2)                                                            # dash pattern of the z_rho boxes (pt on, pt off)


def dashed_box(box, i):
    """Dashed outline, median, whiskers and caps of box i (the z_rho boxes)."""
    for line in [box["boxes"][i], box["medians"][i]] + box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
        line.set_linestyle((0, XY_DASHES))


if "z_rho_dag_minus_rho_s_signed_xy" in data and not args.all_clones:
    xy_rows = data[(data.gene_x == PAIRS[XY][0]) & (data.gene_y == PAIRS[XY][1])]
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    #                      for r, x in zip(d.loc[d[column].notna(), "rep"], v)]
    METRICS_XY = [("z_rho", "z_rho_tb", r"$z_\rho$"), ("direction_and_sign", "z_rho_dag_minus_rho_s_signed_{}", r"$z_\mathrm{dir}$")]
    has_edge = lambda m, direction: WIRING[MOTIFS[m]][(1, 2) if direction == "xy" else (2, 1)] != 0      # X = gene 2 (index 1), Y = gene 3 (index 2)
    rows, ticks, tick_labels, centres = [], [], [], []
    for m, motif in enumerate(MOTIFS):
        d = xy_rows[xy_rows.motif == motif]
        centres.append(1 + 3.0 * m + 0.6)
        for s, (statistic, column_pattern, metric_label) in enumerate(METRICS_XY):
            x0 = 1 + 3.0 * m + 1.2 * s                                             # metric centre; X->Y left, Y->X right
            for k, (direction, label) in enumerate(XY_DIRECTIONS):
                column = column_pattern.format(direction)
                v = d[column].dropna().values
                box = ax.boxplot([v], positions=[x0 + (k - 0.5) * 0.46], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.38)
                paper_box(box, 0, direction_colour(m, XY, direction))
                if not has_edge(m, direction):
                    dashed_box(box, 0)
                rows += [dict(motif=motif, direction=label.replace(r"$\rightarrow$", "->"), true_edge=has_edge(m, direction), statistic=statistic, column=column, rep=r, value=x)
                         for r, x in zip(d.loc[d[column].notna(), "rep"], v)]
            ticks.append(x0)
            tick_labels.append(metric_label)
    pd.DataFrame(rows).to_csv(os.path.join(args.plot_data_dir, "z_rho_and_direction_XY_plot_data.csv"), index=False)      # exactly what is plotted
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlim(ticks[0] - 0.8, ticks[-1] + 0.8)
    for m in range(len(MOTIFS)):
        ax.annotate(PAPER_MOTIF_NAMES[m], (centres[m], 0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points",
                    ha="center", va="top", fontsize=8, annotation_clip=False, linespacing=1.0)
    handles = [Line2D([0], [0], color=direction_colour(0, XY, "xy"), linewidth=LINE_PT), Line2D([0], [0], color=direction_colour(0, XY, "yx"), linewidth=LINE_PT),
               Line2D([0], [0], color="black", linewidth=LINE_PT, linestyle=(0, XY_DASHES)),
               Line2D([], [], linestyle="none")]
    ax.legend(handles, [XY_DIRECTIONS[0][1], XY_DIRECTIONS[1][1], "no edge",
                        r"$z_\mathrm{dir} = \mathrm{sign}(\hat{\rho}^{\dagger})\;z(|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|)$"], frameon=False, ncol=4,
              loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, borderpad=0, handlelength=1.6, handletextpad=0.3, columnspacing=0.8)
    ax.set_ylabel("$z$-score")
    ax.set_facecolor("none")
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
    save_box_plot(fig, ax, os.path.join(args.out_dir, "z_rho_and_direction_XY.pdf"))


# ================================================================================================================================
# (user) second version of z_rho_and_direction_XY.pdf: two side-by-side panels in one PDF, z_rho (left) and
# z_rho_dag_minus_rho_s = sign(rho_dag) x z-score of (|rho_dag| - |rho_s|) (right), each with its full name as y label. X,Y pair only; per motif X->Y (orange) and Y->X (green);
# dashed = the motif has no edge in that direction (from WIRING), solid = edge. Whole PDF TWO_PANEL_W_PT x BOX_TOTAL_H_PT incl. all text.
# Output: z_rho_and_direction_XY_two_panels.pdf ; plot data = z_rho_and_direction_XY_plot_data.csv (same values, written above).
# ================================================================================================================================
TWO_PANEL_W_PT, TWO_PANEL_GAP_PT = 440, 58               # whole PDF width; space between the panels (room for the right panel's y label and ticks)
TWO_PANEL_YLABELS = ["$z$-score of\nco-expression $z_\\rho$",  # was "$z$-score of expression\ncorrelation $z_\\rho$"
                     "$\\mathrm{sign}(\\hat{\\rho}^{\\dagger})\\times z$-score of\n$(|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|)$"]


def save_two_panels(fig, axes, path):
    """Both axes the same size; width and height corrected until the written PDF is TWO_PANEL_W_PT x BOX_TOTAL_H_PT."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 9.0, 5.0
    fig.set_size_inches(fw, fh)
    w, h = (TWO_PANEL_W_PT - 40.0 - TWO_PANEL_GAP_PT) / 2, BOX_TOTAL_H_PT - 30.0
    for _ in range(40):
        axes[0].set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, h / 72 / fh])
        axes[1].set_position([(1.2 + (w + TWO_PANEL_GAP_PT) / 72) / fw, 1.5 / fh, w / 72 / fw, h / 72 / fh])
        width, height = pdf_size(fig)
        if abs(width - TWO_PANEL_W_PT) < 0.1 and abs(height - BOX_TOTAL_H_PT) < 0.1:
            break
        w += (TWO_PANEL_W_PT - width) / 2
        h += BOX_TOTAL_H_PT - height
    finish(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} x {height:.2f} pt, each axes {w:.1f} x {h:.1f} pt")


if "z_rho_dag_minus_rho_s_signed_xy" in data and not args.all_clones:
    fig, axes = plt.subplots(1, 2)
    fig.patch.set_alpha(0)
    centres = [1 + 1.5 * m for m in range(len(MOTIFS))]
    for ax, (statistic, column_pattern, _), ylabel in zip(axes, METRICS_XY, TWO_PANEL_YLABELS):
        for y in (THRESHOLD, -THRESHOLD):
            ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
        for m, motif in enumerate(MOTIFS):
            d = xy_rows[xy_rows.motif == motif]
            for k, (direction, label) in enumerate(XY_DIRECTIONS):
                box = ax.boxplot([d[column_pattern.format(direction)].dropna().values], positions=[centres[m] + (k - 0.5) * 0.46], patch_artist=True,
                                 showfliers=True, flierprops=FLIERPROPS, widths=0.38)
                paper_box(box, 0, direction_colour(m, XY, direction))
                if not has_edge(m, direction):
                    dashed_box(box, 0)
        ax.set_xticks(centres, PAPER_MOTIF_NAMES)
        for t in ax.get_xticklabels():
            t.set_linespacing(1.0)
        ax.set_xlim(centres[0] - 0.75, centres[-1] + 0.75)
        ax.set_ylabel(ylabel, linespacing=1.1)
        ax.set_facecolor("none")
        ax.tick_params(axis="both", which="both", top=False, right=False)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([0], [0], color=direction_colour(0, XY, "xy"), linewidth=LINE_PT), Line2D([0], [0], color=direction_colour(0, XY, "yx"), linewidth=LINE_PT),
               Line2D([0], [0], color="black", linewidth=LINE_PT, linestyle=(0, XY_DASHES))]
    axes[0].legend(handles, [XY_DIRECTIONS[0][1], XY_DIRECTIONS[1][1], "no edge"], frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0),
                   borderaxespad=0.2, borderpad=0, handlelength=1.6, handletextpad=0.3, columnspacing=0.8)
    save_two_panels(fig, axes, os.path.join(args.out_dir, "z_rho_and_direction_XY_two_panels.pdf"))
