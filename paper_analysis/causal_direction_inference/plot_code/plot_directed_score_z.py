"""Box plots of the z-scores of the directed score T = sign(rho_cross) * (|rho_cross| - |rho_s|) for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (same style, scenarios and 100 replicates as plot_z_scores_cross_correlation.py).
Produces : z_directed_score_bootstrap.pdf   z = T / SD of the clone bootstrap
           [2026-12-03 removed with the sandwich variance: z_directed_score_analytic.pdf, z_directed_score_analytic_pkg_sigmaC.pdf]
           z_rho_cross_minus_rho_s.pdf      [2026-11-17] z_dir = (|rho_cross| - |rho_s|) / exact SD, the direction test (z_h = h-corrected SD: ..._h_corrected.pdf) (see directed_score_z_scores.py)
           z_signed_rho_cross_minus_rho_s.pdf   [2026-11-19] sign(rho_cross) * z_dir of the same direction (user)
           (a statistic missing or empty in the table is skipped: no bootstrap at 12,000 clones)
           solid boxes: X(t1) -> Y(t2) (xy), dashed boxes: Y(t1) -> X(t2) (yx); dashed horizontal lines at +-1.96.
Input    : analysis_data/directed_score_z_scores.csv (made by analysis_code/directed_score_z_scores.py). No analysis is done here.
Also saves the plotted values to plot_data/directed_score_z_plot_data.csv (long format: scenario, rep, statistic, value).
Usage    : python plot_directed_score_z.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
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

THRESHOLD = 1.96
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \dashv \mathrm{A}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]
YLABEL = r"$z$-score of $\mathrm{sign}(\hat{\rho}^{\dagger})\,(|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|)$"
# PLOTS = {"z_boot": "z_directed_score_bootstrap.pdf", "z_an": "z_directed_score_analytic.pdf", "z_anpkg": "z_directed_score_analytic_pkg_sigmaC.pdf"}   # [2026-11-17 replaced: + z_h]
# PLOTS = {"z_boot": "z_directed_score_bootstrap.pdf", "z_an": "z_directed_score_analytic.pdf", "z_anpkg": "z_directed_score_analytic_pkg_sigmaC.pdf",
#          "z_h": "z_rho_cross_minus_rho_s.pdf"}   # [2026-11-17 replaced: the sandwich z_sw is the direction test; z_h kept for comparison]
# PLOTS = {"z_boot": "z_directed_score_bootstrap.pdf", "z_an": "z_directed_score_analytic.pdf", "z_anpkg": "z_directed_score_analytic_pkg_sigmaC.pdf",
#          "z_h": "z_rho_cross_minus_rho_s_h_corrected.pdf", "z_sw": "z_rho_cross_minus_rho_s.pdf"}   # [2026-11-19 replaced: + z_sw_signed]
# PLOTS = {"z_boot": "z_directed_score_bootstrap.pdf", "z_an": "z_directed_score_analytic.pdf", "z_anpkg": "z_directed_score_analytic_pkg_sigmaC.pdf",      [2026-12-03 replaced: z_an / z_anpkg (sandwich SDs) removed]
PLOTS = {"z_boot": "z_directed_score_bootstrap.pdf",
         # "z_h": "z_rho_cross_minus_rho_s_h_corrected.pdf", "z_sw": "z_rho_cross_minus_rho_s.pdf",      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
         "z_h": "z_rho_cross_minus_rho_s_h_corrected.pdf", "z_dir": "z_rho_cross_minus_rho_s.pdf",
         # "z_sw_signed": "z_signed_rho_cross_minus_rho_s.pdf"}      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
         "z_dir_signed": "z_signed_rho_cross_minus_rho_s.pdf"}
YLABELS = {"z_h": r"$z$-score of $|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$"}     # [2026-11-17] z_h is the unsigned difference (the direction test); others: YLABEL

project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
# ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "directed_score_z_scores.csv"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "directed_score_z_scores_12k.csv"))
# ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
# ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
# [2026-11-19] (user) signed direction test: z_sw multiplied by the sign of rho_cross of the same direction (r_xy / r_yx in the table),
# i.e. sign(rho_cross) (|rho_cross| - |rho_s|) / sandwich SD; positive = activation, negative = repression. Only a sign flip, saved in plot_data.
for d in ("xy", "yx"):
    # if f"z_sw_{d}" in data and f"r_{d}" in data:      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
    if f"z_dir_{d}" in data and f"r_{d}" in data:
        # data[f"z_sw_signed_{d}"] = np.sign(data[f"r_{d}"]) * data[f"z_sw_{d}"]      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
        data[f"z_dir_signed_{d}"] = np.sign(data[f"r_{d}"]) * data[f"z_dir_{d}"]
# [2026-11-17] statistics missing or empty in this table are skipped (12,000 clones: no bootstrap; tables made before 2026-11-17: no z_h)
PLOTS = {p: f for p, f in PLOTS.items() if all(f"{p}_{d}" in data and data[f"{p}_{d}"].notna().any() for d in ("xy", "yx"))}
used = [f"{p}_{d}" for p in PLOTS for d in ("xy", "yx")]
data.melt(id_vars=["scenario", "rep"], value_vars=used, var_name="statistic", value_name="value").to_csv(
    os.path.join(args.plot_data_dir, "directed_score_z_plot_data.csv"), index=False)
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


# for prefix, pdf_name in PLOTS.items():
#     fig, ax = plt.subplots(figsize=(11, 6))
#     ax.set_facecolor("none")
#     fig.patch.set_alpha(0)
#     for y in (THRESHOLD, -THRESHOLD):
#         ax.axhline(y, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))
#     positions = range(1, len(SCENARIOS) + 1)
#     for k, d in enumerate(("xy", "yx")):
#         values = [data.loc[data.scenario == s, f"{prefix}_{d}"].dropna().values for s in SCENARIOS]
#         box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=False, widths=0.3)
#         for i, colour in enumerate(COLOURS):
#             style_box(box, i, colour, dashed=(k == 1))
#     ax.plot([], [], color="black", linestyle="-", label=r"$\mathrm{X}(t_1) \to \mathrm{Y}(t_2)$")
#     ax.plot([], [], color="black", linestyle="--", label=r"$\mathrm{Y}(t_1) \to \mathrm{X}(t_2)$")
#     ax.legend(frameon=False)
#     ax.set_xticks(list(positions))
#     ax.set_xticklabels(LABELS)
#     # ax.set_ylabel(YLABEL)   # [2026-11-17 replaced]
#     ax.set_ylabel(YLABELS.get(prefix, YLABEL))
#     ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
#     for artist in fig.findobj():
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
    # ax.legend(handles, names, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, borderpad=0,
    #           handlelength=2.0, handletextpad=0.4, columnspacing=1.2)   # [2026-11-19 replaced: at 150 pt the legend overhung the right edge]
    ax.legend(handles, names, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, borderpad=0,
              handlelength=1.5, handletextpad=0.3, columnspacing=0.8)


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


# SIZE_OF = {"z_sw_signed": (150, 110)}                    # [2026-11-19] (user) (total PDF width incl. text, axes height without legend/text) in pt   # [2026-11-19 replaced (user): one size for all, 150 x 90]
SIZE_OF = {}


# def save_box_plot(fig, ax, path):   # [2026-11-19 replaced: + total_w, axes_h]
def save_box_plot(fig, ax, path, total_w=BOX_WIDTH_PT, axes_h=BOX_AXES_H_PT):
    """Axes BOX_AXES_H_PT high; the axes width is corrected until the written PDF is BOX_WIDTH_PT wide."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w = total_w - 40.0
    for _ in range(30):
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, axes_h / 72 / fh])
        width = pdf_width(fig)
        if abs(width - total_w) < 0.1:
            break
        w += total_w - width
    finish(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} pt wide, axes {w:.1f} x {axes_h} pt")

# PAPER_YLABELS = {"z_h": "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$ ($h$-corrected)", "z_sw": "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$",      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
PAPER_YLABELS = {"z_h": "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$ ($h$-corrected)", "z_dir": "$z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$",
                  # "z_sw_signed": "$\\mathrm{sign}(\\hat{\\rho}^{\\dagger})\\,\\times$ $z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$"}   # [2026-11-19]      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
                  "z_dir_signed": "$\\mathrm{sign}(\\hat{\\rho}^{\\dagger})\\,\\times$ $z$-score of\n$|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$"}   # [2026-11-19]
PAPER_YLABEL = "$z$-score of $\\mathrm{sign}(\\hat{\\rho}^{\\dagger})$\n$(|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|)$"
for prefix, pdf_name in PLOTS.items():
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    positions = range(1, len(SCENARIOS) + 1)
    for k, d in enumerate(("xy", "yx")):
        values = [data.loc[data.scenario == s, f"{prefix}_{d}"].dropna().values for s in SCENARIOS]
        # box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=False, widths=0.3)   # [2026-11-19 replaced (user): outliers shown]
        box = ax.boxplot(values, positions=[p + (-0.2 if k == 0 else 0.2) for p in positions], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.3)
        for i, v in enumerate(values):                                          # z-scores: significant at |z| > 1.96
            paper_box(box, i, sign_colour(np.median(v), THRESHOLD), dashed=(k == 1))
    direction_legend(ax)
    paper_axes(ax, PAPER_YLABELS.get(prefix, PAPER_YLABEL))
    # save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name))   # [2026-11-19 replaced: per-plot size]
    save_box_plot(fig, ax, os.path.join(args.out_dir, pdf_name), *SIZE_OF.get(prefix, (BOX_WIDTH_PT, BOX_AXES_H_PT)))
