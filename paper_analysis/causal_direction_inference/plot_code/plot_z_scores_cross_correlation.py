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
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

matplotlib.use("Agg")                                   # draw to files only, no display needed
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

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

project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
# ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv"))
# ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
# ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
used = sorted({c for columns, _, _ in PLOTS.values() for c in columns})
long = data.melt(id_vars=["scenario", "rep"], value_vars=used, var_name="statistic", value_name="value")
long.to_csv(os.path.join(args.plot_data_dir, "z_scores_plot_data.csv"), index=False)        # exactly what is plotted
# [2026-11-17 replaced by the paper-style block at the end: 8 pt / 6 pt text, 0.5 pt lines, 180 pt wide]


# def style_box(box, i, colour, dashed=False):
#     box["boxes"][i].set_facecolor("none")
#     box["boxes"][i].set_edgecolor(colour)
#     box["boxes"][i].set_linewidth(2)
#     if dashed:
#         box["boxes"][i].set_linestyle("--")
#     box["medians"][i].set_color(colour)
#     box["medians"][i].set_linewidth(2)
#     for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
#         line.set_color(colour)
#         line.set_linewidth(2)


# figures = []
# for name, (columns, ylabel, pdf_name) in PLOTS.items():
#     fig, ax = plt.subplots(figsize=(11, 6))
#     ax.set_facecolor("none")
#     fig.patch.set_alpha(0)
#     for y in (THRESHOLD, -THRESHOLD):
#         ax.axhline(y, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))
#     positions = range(1, len(SCENARIOS) + 1)
#     for k, column in enumerate(columns):
#         shift = 0 if len(columns) == 1 else (-0.2 if k == 0 else 0.2)
#         values = [data.loc[data.scenario == s, column].dropna().values for s in SCENARIOS]
#         box = ax.boxplot(values, positions=[p + shift for p in positions], patch_artist=True, showfliers=False,
#                          widths=0.3)
#         for i, colour in enumerate(COLOURS):
#             style_box(box, i, colour, dashed=(k == 1))
#     if len(columns) == 2:                           # legend: solid = X -> Y direction, dashed = Y -> X
#         ax.plot([], [], color="black", linestyle="-", label=r"$z(\hat{\rho}^{\dagger}_{1 \to 2})$")
#         ax.plot([], [], color="black", linestyle="--", label=r"$z(\hat{\rho}^{\dagger}_{2 \to 1})$")
#         ax.legend(frameon=False)
#     ax.set_xticks(list(positions))
#     ax.set_xticklabels(LABELS)
#     ax.set_ylabel(ylabel)
#     ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
#     figures.append((name, fig, ax, pdf_name))

# # z_rho and z_rho_s are drawn on the same y-axis limits (the union of the two automatic ranges)
# shared = [ax.get_ylim() for name, fig, ax, pdf_name in figures if name in SHARED_YLIM]
# for name, fig, ax, pdf_name in figures:
#     if name in SHARED_YLIM:
#         ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
#     for artist in fig.findobj():                  # no clips/masks (Illustrator)
#         if hasattr(artist, "set_clip_on"):
#             artist.set_clip_on(False)
#     fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
#     plt.close(fig)
#     print(pdf_name)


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
# LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT, MATRIX_PT = 0.5, 180, 90, 43   # [2026-11-19 replaced (user): all figure 3 box plots 150 pt wide incl. text, axes 90 pt high]
LINE_PT, BOX_WIDTH_PT, BOX_AXES_H_PT, MATRIX_PT = 0.5, 150, 90, 43
# PAPER_LABELS = ["A, B", r"A$\!\rightarrow\!$B", r"A$\!\dashv\!$B", "A$\\!\\dashv\\!$B\nB$\\!\\dashv\\!$A", "A$\\!\\dashv\\!$B\nB$\\!\\rightarrow\\!$A", "A$\\!\\rightarrow\\!$B\nB$\\!\\rightarrow\\!$A"]   # \! = less space around the arrows   # [2026-11-17 replaced (user): numbers 1-6 only, the network notation is added in the figure]
COLOUR_OF = dict(zip(SCENARIOS, COLOURS))                                       # each network keeps its colour
SCENARIOS = ["A_B", "A_to_B", "A_and_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A"]   # order of the user's notation 1-6
COLOURS = [COLOUR_OF[s] for s in SCENARIOS]
PAPER_LABELS = ["1", "2", "3", "4", "5", "6"]

# [2026-11-17] box colour as in the old figure (plot_v2.ipynb rule) in the benchmark ground-truth colours (plot_ground_truth_50pt.py):
# blue = median significantly positive, red = significantly negative, grey = not significant (|median z| <= 1.96); second direction dotted
ACTIVATION, REPRESSION, NOT_SIGNIFICANT = "#2c52a0", "#d03031", "#8C8C8C"
sign_colour = lambda median, threshold: ACTIVATION if median > threshold else (REPRESSION if median < -threshold else NOT_SIGNIFICANT)
DIRECTION_NAMES = [r"X(t$_\mathregular{1}$)$\rightarrow$Y(t$_\mathregular{2}$)", r"Y(t$_\mathregular{1}$)$\rightarrow$X(t$_\mathregular{2}$)"]


FLIERPROPS = {"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": 0.5}   # [2026-11-19] outliers: open circles beyond 1.5 IQR


def paper_box(box, i, colour, dashed=False):
    """Unfilled box, whiskers, caps and median of box i in one colour, 0.5 pt (dashed for the second direction)."""
    box["fliers"][i].set_markeredgecolor(colour)                                # [2026-11-19] outliers in the box colour
    box["fliers"][i].set_visible(len(box["fliers"][i].get_xdata()) > 0)          # an empty flier line sits at the origin and would widen the crop box
    box["boxes"][i].set_facecolor("none"); box["boxes"][i].set_edgecolor(colour); box["boxes"][i].set_linewidth(LINE_PT)
    if dashed:
        box["boxes"][i].set_linestyle(":")                                       # second direction dotted (old figure)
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
    handles = [Line2D([0], [0], color="black", linestyle=st, linewidth=LINE_PT) for st in ("-", ":")]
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


# AXES_H_PT_OF = {"z_dagger": 110}   # [2026-11-19 replaced (user): z_rho_s as tall as z_dagger, 140 pt wide]
# AXES_H_PT_OF = {"z_dagger": 110, "z_rho_s": 110}        # [2026-11-19] (user) taller axes (frame height, without the tick numbers) for these plots   # [2026-11-19 replaced (user): one size for all, 150 x 90]
AXES_H_PT_OF = {}
# WIDTH_PT_OF = {"z_rho_s": 140}                          # [2026-11-19] (user) total PDF width incl. text; others BOX_WIDTH_PT   # [2026-11-19 replaced (user): one size for all]
WIDTH_PT_OF = {}
Y_TOP_OF = {"z_dagger": 20}                             # [2026-11-19] (user) y axis reaches +20 (tick 20 marked)


# def save_box_plot(fig, ax, path):   # [2026-11-19 replaced: + axes_h]
# def save_box_plot(fig, ax, path, axes_h=BOX_AXES_H_PT):   # [2026-11-19 replaced: + total_w]
def save_box_plot(fig, ax, path, axes_h=BOX_AXES_H_PT, total_w=BOX_WIDTH_PT):
    """Axes BOX_AXES_H_PT high; the axes width is corrected until the written PDF is BOX_WIDTH_PT wide."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w = total_w - 40.0
    for _ in range(30):
        # ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, BOX_AXES_H_PT / 72 / fh])   # [2026-11-19 replaced: axes_h]
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, axes_h / 72 / fh])
        width = pdf_width(fig)
        if abs(width - total_w) < 0.1:
            break
        w += total_w - width
    finish(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} pt wide, axes {w:.1f} x {axes_h} pt")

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
        # box = ax.boxplot(values, positions=[p + shift for p in positions], patch_artist=True, showfliers=False, widths=0.3)   # [2026-11-19 replaced (user): outliers shown]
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
    if name in Y_TOP_OF:                                                         # [2026-11-19] (user) y axis up to this value so its tick is marked
        ax.set_ylim(top=max(ax.get_ylim()[1], Y_TOP_OF[name]))
    # save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name))   # [2026-11-19 replaced: per-plot axes height]
    save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name), AXES_H_PT_OF.get(name, BOX_AXES_H_PT), WIDTH_PT_OF.get(name, BOX_WIDTH_PT))
