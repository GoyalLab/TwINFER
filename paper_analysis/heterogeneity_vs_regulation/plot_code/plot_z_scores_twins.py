"""Box plots of z_rho, z_rho_s and z_rho_Delta for the four heterogeneity_vs_regulation scenarios (A,B and A->B; single state and two states).

Figure   : heterogeneity_vs_regulation (Figure 2).
Produces : z_rho_3000_twins_no_drift.pdf, z_rho_s_3000_twins_no_drift.pdf, z_rho_delta_3000_twins_no_drift.pdf  (one box per scenario, 100 replicates;
           3000 = --n-twins; the "_no_drift" in the file names is part of the names the script writes).
           z_rho: all four scenarios; z_rho_s: A->B single state and both two-state scenarios; z_rho_Delta: both two-state scenarios.
Input    : analysis_data/twin_covariance_decomposition_z_scores.csv (made by analysis_code/twin_covariance_decomposition_z_scores.py);
           rows with N == n_twins are used, columns scenario, rep, z_rho, z_rho_s, z_rho_Delta. No analysis is done here.
Y axes   : z_rho and z_rho_s share the same y-axis limits.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), unfilled boxes without outliers,
           dashed lines at +-1.96 (p < 0.05 two-sided for all three statistics). Colours: the four fixed scenario colours of
           heterogeneity_vs_regulation/plot_v2.ipynb (A,B / A->B / 2-state A->B / 2-state A,B).

--n-twins N (default 3000): rows with N == n_twins are plotted and the files are named z_rho_<N>_twins_no_drift.pdf etc.
           3000 twin pairs at t2 is the final setting: 12,000 clones in total in the two-time-point design (1 : 1 : 2 = twins at t1 :
           twins at t2 : cross clones).
           The plotted values are saved to plot_data/<N>_twins/z_scores_plot_data_no_drift.csv (long format: scenario, rep, statistic, value).

Usage    : python plot_z_scores_twins.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR] [--n-twins 3000]
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box, pdf_width
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12})

# %% Settings
# N_TWINS = 6000   # replaced: N_TWINS is set from --n-twins below
THRESHOLD = 1.96                                  # dashed lines at +-THRESHOLD
#           r"$\mathrm{A,\ B}$" "\ndrift", r"$\mathrm{A} \rightarrow \mathrm{B}$" "\ndrift"]            # upright math text (Computer Modern), second line in Arial
SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)", "A_to_B (drift)", "A_B (drift)"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n2 states", r"$\mathrm{A,\ B}$" "\n2 states",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\ndrift", r"$\mathrm{A,\ B}$" "\ndrift"]            # upright math text (Computer Modern), second line in Arial
COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39", "#7b4fa3", "#2a6fb0"]
# PLOTS = [("z_rho", r"z-score of expression correlation $z_\rho$", "z_rho_6000_twins.pdf"),   # replaced: file names carry the N of --n-twins
#          ("z_rho_s", r"z-score of twin-shared correlation $z_{\rho_s}$", "z_rho_s_6000_twins.pdf"),
#          ("z_rho_Delta", r"z-score of twin-difference correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_6000_twins.pdf")]
PLOTS = [("z_rho", r"z-score of expression correlation $z_\rho$", "z_rho_{n}_twins.pdf"),          # {n} = --n-twins
         ("z_rho_s", r"z-score of twin-shared correlation $z_{\rho_s}$", "z_rho_s_{n}_twins.pdf"),
         ("z_rho_Delta", r"z-score of twin-difference correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_{n}_twins.pdf")]

figure_data = os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "final_figure_data", "heterogeneity_vs_regulation")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_covariance_decomposition_z_scores.csv"))
ap.add_argument("--out-dir", default=os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "final_plots", "heterogeneity_vs_regulation"))
ap.add_argument("--no-drift", action="store_true", default=True, help="leave out the two drift scenarios (default, the final figure 2); files get the suffix _no_drift")
# removed: ap.add_argument("--with-drift", dest="no_drift", action="store_false", help="all six scenarios including drift (not in the final figure)")
ap.add_argument("--n-twins", type=int, default=3000, help="twin pairs per replicate (3000 = 12,000 clones in total)")
ap.add_argument("--plot-data-dir", default=None, help="default: final_figure_data/heterogeneity_vs_regulation/plot_data/<N>_twins")
args = ap.parse_args()
N_TWINS = args.n_twins
# PLOTS = [(column, ylabel, pdf_name.replace("6000_twins", f"{N_TWINS}_twins")) for column, ylabel, pdf_name in PLOTS]   # replaced: {n} placeholder
PLOTS = [(column, ylabel, pdf_name.format(n=N_TWINS)) for column, ylabel, pdf_name in PLOTS]
args.plot_data_dir = args.plot_data_dir or os.path.join(figure_data, "plot_data", f"{N_TWINS}_twins")
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

if args.no_drift:                                 # first four scenarios only (single state and 2 states)
    SCENARIOS, LABELS, COLOURS = SCENARIOS[:4], LABELS[:4], COLOURS[:4]
    PLOTS = [(column, ylabel, pdf_name.replace(".pdf", "_no_drift.pdf")) for column, ylabel, pdf_name in PLOTS]
    KEEP = {"z_rho": [0, 1, 2, 3], "z_rho_s": [1, 2, 3], "z_rho_Delta": [2, 3]}      # scenarios drawn per statistic (indices into SCENARIOS)
# else:   # only reached with the removed --with-drift option (all six scenarios)
#     KEEP = {column: list(range(len(SCENARIOS))) for column, _, _ in PLOTS}

data = pd.read_csv(args.data)
# z_rho_delta, q_rho_delta, rho_delta renamed to z_rho_Delta, q_rho_Delta, rho_Delta: csvs written before the rename are read with the new names
data = data.rename(columns=lambda c: c.replace("rho_delta", "rho_Delta"))
data = data[data.N == N_TWINS]
assert len(data), f"no rows with N == {N_TWINS} in {args.data}"
suffix = "_no_drift" if args.no_drift else ""
data[data.scenario.isin(SCENARIOS)].melt(id_vars=["scenario", "rep", "N"], value_vars=[c for c, _, _ in PLOTS], var_name="statistic", value_name="value") \
    .to_csv(os.path.join(args.plot_data_dir, f"z_scores_plot_data{suffix}.csv"), index=False)  # the plotted values

SHARED_YLIM = ("z_rho", "z_rho_s")                  # statistics drawn with the same y-axis limits
#         box["boxes"][i].set_facecolor("none")
#         box["boxes"][i].set_edgecolor(colour)
#         box["boxes"][i].set_linewidth(2)
#         box["medians"][i].set_color(colour)
#         box["medians"][i].set_linewidth(2)
# 
# # z_rho and z_rho_s are drawn on the same y-axis limits (the union of the two automatic ranges)


# ================================================================================================================================
# PAPER STYLE (user): each PDF WIDTH_PT = 110 pt wide including all text (measured on the written PDF), same font sizes as
# the other paper plots (axis labels and tick labels 8 pt, nothing below 6 pt), every line 0.5 pt, axes AXES_H_PT high in all three plots.
# z_rho and z_rho_s keep the same y-axis limits. No clips (Illustrator).
# ================================================================================================================================
import numpy as np
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, WIDTH_PT, AXES_H_PT = 0.5, 110, 90
WIDTHS_PT = {"z_rho": 150, "z_rho_s": 110, "z_rho_Delta": 80}  # (user) PDF width per plot incl. text; others WIDTH_PT
GROUP_OFFSET_PT = 14.5  # second label line: points below the x axis
X_MARGIN = 0.38  # x axis from the first box - X_MARGIN to the last box + X_MARGIN
PAPER_LABELS = ["A, B", r"A$\!\rightarrow\!$B", r"A$\!\rightarrow\!$B", "A, B", r"A$\!\rightarrow\!$B", "A, B"]
PAPER_GROUPS = ["1 state", "1 state", "2 states", "2 states", "drift", "drift"]   # second label line, one per run of equal neighbours
PAPER_YLABELS = {"z_rho": "z-score of expression\ncorrelation $z_\\rho$", "z_rho_s": "z-score of twin-shared\ncorrelation $z_{\\rho_s}$",
                 "z_rho_Delta": "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$"}


figures = []
for column, ylabel, pdf_name in PLOTS:
    keep = KEEP[column]
    scenarios, labels, colours = [SCENARIOS[i] for i in keep], [PAPER_LABELS[i] for i in keep], [COLOURS[i] for i in keep]
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    values = [data.loc[data.scenario == s, column].dropna().values for s in scenarios]
    box = ax.boxplot(values, positions=range(1, len(scenarios) + 1), patch_artist=True, showfliers=True, widths=0.4,
                     flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": LINE_PT})   # whiskers 1.5 IQR, points beyond = outliers
    for i, colour in enumerate(colours):
        box["fliers"][i].set_markeredgecolor(colour)
        box["fliers"][i].set_visible(len(box["fliers"][i].get_xdata()) > 0)   # an empty flier line sits at the origin and would widen the crop box
        box["boxes"][i].set_facecolor("none"); box["boxes"][i].set_edgecolor(colour); box["boxes"][i].set_linewidth(LINE_PT)
        box["medians"][i].set_color(colour); box["medians"][i].set_linewidth(LINE_PT)
        for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
            line.set_color(colour); line.set_linewidth(LINE_PT)
    ax.set_xticks(range(1, len(scenarios) + 1), labels)
    groups = [PAPER_GROUPS[i] for i in keep]
    under = blended_transform_factory(ax.transData, ax.transAxes)
    start = 0
    for j in range(1, len(groups) + 1):                                         # one group label per run of equal neighbours
        if j == len(groups) or groups[j] != groups[start]:
            x0, x1 = start + 1, j                                               # box positions of the run
            ax.annotate(groups[start], xy=((x0 + x1) / 2, 0), xycoords=under, xytext=(0, -GROUP_OFFSET_PT), textcoords="offset points",
                        ha="center", va="top", fontsize=8, annotation_clip=False)
            line_y = ScaledTranslation(0, -(GROUP_OFFSET_PT - 1) / 72, fig.dpi_scale_trans)
            ax.add_line(Line2D([x0 - 0.3, x1 + 0.3], [0, 0], transform=under + line_y, color="black", linewidth=LINE_PT, clip_on=False))
            start = j
    ax.set_xlim(1 - X_MARGIN, len(scenarios) + X_MARGIN)
    ax.set_ylabel(PAPER_YLABELS[column])
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
    figures.append((column, fig, ax, pdf_name))

shared = [ax.get_ylim() for column, fig, ax, pdf_name in figures if column in SHARED_YLIM]
for column, fig, ax, pdf_name in figures:
    if column in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{pdf_name}: text smaller than 6 pt: {small}")
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    WIDTH_PT = WIDTHS_PT.get(column, 110)  # per-plot width
    w = WIDTH_PT - 40.0
    for _ in range(30):                                                         # axes width corrected until the PDF is WIDTH_PT wide
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, AXES_H_PT / 72 / fh])
        width = pdf_width(fig)
        if abs(width - WIDTH_PT) < 0.1:
            break
        w += WIDTH_PT - width
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches=content_box(fig), pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    r = fig.canvas.get_renderer(); ext = [t.get_window_extent(r) for t in ax.get_xticklabels()]  # check: gaps between tick labels (pt)
    gaps = [round((b.x0 - a.x1) * 72 / fig.dpi, 1) for a, b in zip(ext, ext[1:])]
    print(f"{pdf_name}: {width:.2f} pt wide, axes {w:.1f} x {AXES_H_PT} pt")
    print(f"   gaps between x labels (pt): {gaps}")
