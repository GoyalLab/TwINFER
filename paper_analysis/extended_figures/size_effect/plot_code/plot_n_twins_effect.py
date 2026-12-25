"""Effect of the number of twin pairs on z_rho, z_rho_s and z_rho_Delta for the six heterogeneity_vs_regulation scenarios.

Figure   : extended_figures / size_effect (moved here from heterogeneity_vs_regulation/plot_code on 2026-11-29; data = the heterogeneity_vs_regulation table).
           Defaults: plots -> final_plots/extended_figures/size_effect/, plot data -> final_figure_data/extended_figures/size_effect/plot_data/
           (before the move: final_plots/heterogeneity_vs_regulation/ and final_figure_data/heterogeneity_vs_regulation/plot_data/n_twins_effect/).
Produces : z_rho_effect_n_twin.pdf, z_rho_s_effect_n_twin.pdf, z_rho_delta_effect_n_twin.pdf
           (x = scenario, within each scenario one box per number of twin pairs, 100 replicates; shaded greyscale, light = few, dark = many).
Input    : final_figure_data/heterogeneity_vs_regulation/analysis_data/twin_covariance_decomposition_z_scores.csv
           (made by heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py);
           columns scenario, rep, N, z_rho, z_rho_s, z_rho_Delta. Other values of N in the csv are ignored. No analysis is done here.
Y axes   : z_rho and z_rho_s share the same y-axis limits.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF); filled grey boxes with black edges,
           outliers shown, light y grid, dotted zero line, dashed lines at +-1.96 (same format as the earlier by-network z_rho_Delta figure).

Now: four scenarios (A,B; A->B; A->B 2 states; A,B 2 states, the order of the paper's figure 2 in plot_v2.ipynb; no drift), N = 250, 500, 1000, 3000,
           6000, 12000 twin pairs (12000 = two independent replicates stacked, see the analysis script), and dashed lines at +-|z| of the two-sided
           p-values 0.10, 0.05, 0.02, 0.01 (1.64, 1.96, 2.33, 2.58; one dash pattern each, legend on the right) instead of +-1.96 only.
           Plotted values: plot_data/n_twins_effect/z_scores_n_twins_plot_data.csv and p_value_lines.csv.

Usage    : python plot_n_twins_effect.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
import sys
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from scipy.stats import norm

matplotlib.use("Agg")                                   # draw to files only, no display needed
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[4] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12, "legend.title_fontsize": 12})

#           r"$\mathrm{A,\ B}$" "\ndrift", r"$\mathrm{A} \rightarrow \mathrm{B}$" "\ndrift"]            # upright math text (Computer Modern), second line in Arial
N_TWINS = [500, 1000, 3000, 6000, 12000]
# heterogeneity_vs_regulation scenario colours (plot_z_scores_twins.py COLOURS, same order), used for the x tick numbers 1-4
# (SHADE / shade(): unused, from a coloured-box test the user rejected)
COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39"]
SHADE = [0.20, 0.40, 0.60, 0.80, 1.00]                                       # fraction of the scenario colour (rest white), per N
GREY = ["#a8a8a8", "#8a8a8a", "#666666", "#3d3d3d", "#141414"]             # box fill, light = few twin pairs (the old greys without the 250 one)
MEDIAN = ["#0b0b0b", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff"]            # median line: black on light, white on dark boxes
P_VALUES = [0.01]                                                            # dashed lines at +-z of the two-sided p-value
P_DASHES = [(0, (5, 3))]


def shade(colour, f):
    """The colour mixed with white: f = 1 the colour itself, f = 0 white."""
    r, g, b = matplotlib.colors.to_rgb(colour)
    return matplotlib.colors.to_hex((1 - f + f * r, 1 - f + f * g, 1 - f + f * b))
SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"]     # order of the paper's figure 2 (plot_v2.ipynb)
#          ("z_rho_Delta", r"$z$-score of twin-difference correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_effect_n_twin.pdf")]
ARROW = r"$\!\rightarrow\!$"                                                 # Arial letters, Computer Modern arrow
LABELS = ["1", "2", "3", "4"]                                               # heterogeneity_vs_regulation inference scenarios 1-4
XLABEL = "scenarios"
# z_rho label: "z-score of gene co-expression" -> "z-score of co-expression" (user)
PLOTS = [("z_rho", r"z-score of" "\n" r"co-expression $z_\rho$", "z_rho_effect_n_twin.pdf"),
         ("z_rho_s", r"z-score of twin-shared" "\n" r"correlation $z_{\hat{\rho}_s}$", "z_rho_s_effect_n_twin.pdf"),
         ("z_rho_Delta", r"z-score of twin-difference" "\n" r"correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_effect_n_twin.pdf")]
BOX_SPACING = 0.16                                                         # distance between the boxes of one scenario

# paper size (user): 234 pt wide = one heterogeneity_vs_regulation null panel, 189 pt high (a null row); 8 pt axis text, 6 pt legends, 0.5 pt lines;
# the p-value key moved from the right of the axes into a row above them (no room at 234 pt)
plt.rcParams.update({"axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6,
                     "legend.title_fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.linewidth": 0.5})
PAPER_W, PAPER_H = 234.0, 189.0                                    # pt
PAPER_LEFT, PAPER_RIGHT, PAPER_BOTTOM, PAPER_TOP = 40.0, 4.0, 28.0, 6.0
PAPER_AX = [PAPER_LEFT / PAPER_W, PAPER_BOTTOM / PAPER_H, (PAPER_W - PAPER_LEFT - PAPER_RIGHT) / PAPER_W, (PAPER_H - PAPER_BOTTOM - PAPER_TOP) / PAPER_H]

figure_data = os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "final_figure_data", "heterogeneity_vs_regulation")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_covariance_decomposition_z_scores.csv"))
extended = os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "{}", "extended_figures", "size_effect")
ap.add_argument("--out-dir", default=extended.format("final_plots"))
ap.add_argument("--plot-data-dir", default=os.path.join(extended.format("final_figure_data"), "plot_data"))
args = ap.parse_args()
os.makedirs(args.plot_data_dir, exist_ok=True)
os.makedirs(args.out_dir, exist_ok=True)  # the extended-figure folder may not exist yet

data = pd.read_csv(args.data)
# z_rho_delta, q_rho_delta, rho_delta renamed to z_rho_Delta, q_rho_Delta, rho_Delta: csvs written before the rename are read with the new names
data = data.rename(columns=lambda c: c.replace("rho_delta", "rho_Delta"))
missing = [n for n in N_TWINS if not (data.N == n).any()]
assert not missing, f"no rows with N = {missing} in {args.data}: rerun analysis_code/twin_covariance_decomposition_z_scores.py"
data[data.scenario.isin(SCENARIOS) & data.N.isin(N_TWINS)].melt(id_vars=["scenario", "rep", "N"], value_vars=[c for c, _, _ in PLOTS],
    var_name="statistic", value_name="value").to_csv(os.path.join(args.plot_data_dir, "z_scores_n_twins_plot_data.csv"), index=False)
P_LINES = [(p, norm.ppf(1 - p / 2), dash) for p, dash in zip(P_VALUES, P_DASHES)]   # (p, |z| threshold, dash pattern)
pd.DataFrame([(p, z) for p, z, _ in P_LINES], columns=["p_two_sided", "abs_z"]).to_csv(os.path.join(args.plot_data_dir, "p_value_lines.csv"), index=False)
# variant plots (user): p = 0.05 lines (|z| = 1.96), no axis titles; files *_p005_nolabels.pdf, lines in p_value_lines_p005_nolabels.csv
VARIANT_SUFFIX = "_p005_nolabels"
VARIANT_P_LINES = [(0.05, norm.ppf(1 - 0.05 / 2), (0, (5, 3)))]
pd.DataFrame([(p, z) for p, z, _ in VARIANT_P_LINES], columns=["p_two_sided", "abs_z"]).to_csv(
    os.path.join(args.plot_data_dir, f"p_value_lines{VARIANT_SUFFIX}.csv"), index=False)

SHARED_YLIM = ("z_rho", "z_rho_s")                  # statistics drawn with the same y-axis limits
figures = []
for column, ylabel, pdf_name in PLOTS:
    fig = plt.figure(figsize=(PAPER_W / 72, PAPER_H / 72))
    ax = fig.add_axes(PAPER_AX)
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    for i, scenario in enumerate(SCENARIOS):
        for j, n in enumerate(N_TWINS):
            values = data.loc[(data.scenario == scenario) & (data.N == n), column].dropna().values
            position = i + (j - (len(N_TWINS) - 1) / 2) * BOX_SPACING
            box = ax.boxplot(values, positions=[position], widths=BOX_SPACING * 0.88, patch_artist=True, showfliers=True,
                             medianprops=dict(color=MEDIAN[j], lw=0.5), whiskerprops=dict(color="#0b0b0b", lw=0.5),
                             capprops=dict(color="#0b0b0b", lw=0.5), boxprops=dict(color="#0b0b0b", lw=0.5),
                             flierprops=dict(marker="o", ms=1.5, mfc="none", mec="#52514e", mew=0.5))  # 0.5 pt lines
            box["boxes"][0].set_facecolor(GREY[j])
    p_handles = []
    for p, z, dash in P_LINES:
        for y in (z, -z):
            ax.axhline(y, color="#52514e", lw=0.5, ls=dash, zorder=1, gid="p_line")  # gid: swapped for the p = 0.05 variant
        p_handles.append(plt.Line2D([], [], color="#52514e", lw=0.5, ls=dash, label=f"p = {p:.2f}"))  # short: the key is one row above the axes
    ax.axhline(0, color="#898781", lw=0.5, ls=":", zorder=1)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels(LABELS)
    for tick, colour in zip(ax.get_xticklabels(), COLOURS):  # scenario numbers in the heterogeneity_vs_regulation colours (user)
        tick.set_color(colour)
    ax.set_xlabel(XLABEL, labelpad=1.5)  # common x label (user)
    ax.set_xlim(-0.55, len(SCENARIOS) - 0.45)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("black")
    figures.append((column, fig, ax, pdf_name))

# z_rho and z_rho_s are drawn on the same y-axis limits (the union of the two automatic ranges)
shared = [ax.get_ylim() for column, fig, ax, pdf_name in figures if column in SHARED_YLIM]
for column, fig, ax, pdf_name in figures:
    if column in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
    for artist in fig.findobj():                  # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", facecolor="none", edgecolor="none", transparent=True)
    print(pdf_name)
    # variant (user): the same plot with the p = 0.05 lines instead of p = 0.01, no axis titles and no scenario labels
    # (y tick numbers kept), same page size; <name>_p005_nolabels.pdf
    for line in [a for a in ax.get_lines() if a.get_gid() == "p_line"]:
        line.remove()
    for p, z, dash in VARIANT_P_LINES:
        for y in (z, -z):
            ax.axhline(y, color="#52514e", lw=0.5, ls=dash, zorder=1, clip_on=False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([])                                                  # no scenario labels (user)
    ax.tick_params(axis="x", length=2)                                      # but x tick marks at the scenario centres (user)
    variant_name = pdf_name.replace(".pdf", VARIANT_SUFFIX + ".pdf")
    fig.savefig(os.path.join(args.out_dir, variant_name), format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(variant_name)

# the keys as a separate plot (user): 2 x the panel width (468 pt); row 1 = number of twin pairs (grey boxes), row 2 = the two-sided p-value
# lines with their |z| (user); each row starts with its title as a text entry (no handle)
LEGEND_W, LEGEND_H = 2 * PAPER_W, 22.0                     # two 6 pt rows
fig = plt.figure(figsize=(LEGEND_W / 72, LEGEND_H / 72))
fig.patch.set_alpha(0)
title_entry = lambda text: plt.Line2D([], [], color="none", label=text)
n_handles = [title_entry("number of twin pairs:")] + [Patch(fc=GREY[j], ec="#0b0b0b", lw=0.5, label=str(n)) for j, n in enumerate(N_TWINS)]
p_handles = [title_entry("two-sided:")] + [plt.Line2D([], [], color="#52514e", lw=0.5, ls=dash, label=f"p = {p:.2f} (|z| = {z:.2f})")
                                           for p, z, dash in P_LINES]
LEGEND_H = 12.0                                             # one 6 pt row
fig.set_size_inches(LEGEND_W / 72, LEGEND_H / 72)
fig.legend(handles=n_handles + [title_entry("")] + p_handles, loc="center", bbox_to_anchor=(0.5, 0.5), ncol=len(n_handles) + 1 + len(p_handles),
           frameon=False, columnspacing=0.8, handlelength=1.2, handletextpad=0.3, borderaxespad=0.1, borderpad=0.1)
for artist in fig.findobj():
    if hasattr(artist, "set_clip_on"):
        artist.set_clip_on(False)
fig.savefig(os.path.join(args.out_dir, "legend_effect_n_twin.pdf"), format="pdf", facecolor="none", edgecolor="none", transparent=True)
plt.close(fig)
print("legend_effect_n_twin.pdf")
