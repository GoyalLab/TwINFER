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
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

matplotlib.use("Agg")
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \dashv \mathrm{A}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]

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
# the plotted quantities (xy = X(t1) vs Y(t2) solid, yx = Y(t1) vs X(t2) dashed)
data["rho_cross_xy"], data["rho_cross_yx"] = data["rho_dag_xy"], data["rho_dag_yx"]
for d in ("xy", "yx"):
    # data[f"abs_rho_cross_{d}_minus_abs_rho_s"] = data[f"rho_dag_{d}"].abs() - data["C_tb"].abs()   # [2026-11-18 renamed: C -> rho_s]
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


# for name, (columns, ylabel, pdf_name) in PLOTS.items():
#     fig, ax = plt.subplots(figsize=(11, 6))
#     ax.set_facecolor("none")
#     fig.patch.set_alpha(0)
#     ax.axhline(0, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))
#     if name == "rho_cross":
#         for sign in (1, -1):
#             ax.axhline(sign * THRESHOLD, linestyle=":", color="black", linewidth=1, alpha=0.7)
#     positions = range(1, len(SCENARIOS) + 1)
#     for k, column in enumerate(columns):
#         values = [data.loc[data.scenario == s, column].dropna().values for s in SCENARIOS]
#         box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=False, widths=0.3)
#         for i, colour in enumerate(COLOURS):
#             style_box(box, i, colour, dashed=(k == 1))
#     ax.plot([], [], color="black", linestyle="-", label=r"$\mathrm{X}(t_1) \to \mathrm{Y}(t_2)$")
#     ax.plot([], [], color="black", linestyle="--", label=r"$\mathrm{Y}(t_1) \to \mathrm{X}(t_2)$")
#     ax.legend(frameon=False)
#     ax.set_xticks(list(positions))
#     ax.set_xticklabels(LABELS)
#     ax.set_ylabel(ylabel)
#     ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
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

PAPER_YLABELS = {"rho_cross": "cross-time\ncorrelation $\\hat{\\rho}^{\\dagger}$", "minus": "$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$",
                 "plus": "$|\\hat{\\rho}^{\\dagger}| + |\\hat{\\rho}_\\Delta|$ (test)"}
# significance used for the colour: rho_cross -> |rho| > 1.96 / sqrt(N_cross - 1) (= |z_dag| > 1.96); |rho_cross| - |rho_s| -> z_h (directed-score table
# of the same systems, next to --data); the test plot stays grey
directed_name = "directed_score_z_scores_12k.csv" if args.data.endswith("_12k.csv") else "directed_score_z_scores.csv"
directed = pd.read_csv(os.path.join(os.path.dirname(args.data), directed_name)).set_index(["scenario", "rep"])
SIGNIFICANCE = {"rho_cross_xy": ("rho_dag_xy", THRESHOLD), "rho_cross_yx": ("rho_dag_yx", THRESHOLD),
                # "abs_rho_cross_xy_minus_abs_rho_s": ("z_sw_xy", 1.96), "abs_rho_cross_yx_minus_abs_rho_s": ("z_sw_yx", 1.96)}   # [2026-11-17] z_sw, was z_h      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
                "abs_rho_cross_xy_minus_abs_rho_s": ("z_dir_xy", 1.96), "abs_rho_cross_yx_minus_abs_rho_s": ("z_dir_yx", 1.96)}   # [2026-11-17] z_dir, was z_h
for column, (source, _) in SIGNIFICANCE.items():
    # if source.startswith(("z_h", "z_sw")):      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
    if source.startswith(("z_h", "z_dir")):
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
        # box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=False, widths=0.3)   # [2026-11-19 replaced (user): outliers shown]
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
