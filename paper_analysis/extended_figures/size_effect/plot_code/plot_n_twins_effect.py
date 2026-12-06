"""Effect of the number of twin pairs on z_rho, z_rho_s and z_rho_Delta for the six heterogeneity_vs_regulation scenarios.

Figure   : extended_figures / size_effect (moved here from heterogeneity_vs_regulation/plot_code on 2026-11-29; data = the Figure 2 table).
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

[2026-11-17] Now: four scenarios (A,B; A->B; A->B 2 states; A,B 2 states, the order of the paper's figure 2 in plot_v2.ipynb; no drift), N = 250, 500, 1000, 3000,
           6000, 12000 twin pairs (12000 = two independent replicates stacked, see the analysis script), and dashed lines at +-|z| of the two-sided
           p-values 0.10, 0.05, 0.02, 0.01 (1.64, 1.96, 2.33, 2.58; one dash pattern each, legend on the right) instead of +-1.96 only.
           Plotted values: plot_data/n_twins_effect/z_scores_n_twins_plot_data.csv and p_value_lines.csv.

Usage    : python plot_n_twins_effect.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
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
# FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"   # [2026-11-29 moved to extended_figures/size_effect: one folder deeper]
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[4] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12, "legend.title_fontsize": 12})

# [2026-11-17 replaced: 12000 twin pairs added, drift scenarios removed (final figure 2), four p-value lines instead of +-1.96]
# N_TWINS = [250, 500, 1000, 3000, 6000]
# GREY = ["#b8b8b8", "#9a9a9a", "#7c7c7c", "#4f4f4f", "#1a1a1a"]            # box fill, light = few twin pairs
# MEDIAN = ["#0b0b0b", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff"]          # median line: black on light, white on dark boxes
# THRESHOLD = 1.96                                                           # dashed lines at +-THRESHOLD
# SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_B (two states)", "A_to_B (two states)", "A_B (drift)", "A_to_B (drift)"]
# LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A,\ B}$" "\n2 states", r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n2 states",
#           r"$\mathrm{A,\ B}$" "\ndrift", r"$\mathrm{A} \rightarrow \mathrm{B}$" "\ndrift"]            # upright math text (Computer Modern), second line in Arial
# N_TWINS = [250, 500, 1000, 3000, 6000, 12000]   # [2026-12-01 replaced (user): 250 removed]
# GREY = ["#c6c6c6", "#a8a8a8", "#8a8a8a", "#666666", "#3d3d3d", "#141414"]   # [2026-12-01 replaced (user): Figure 2 scenario colours, see SHADE]
# MEDIAN = ["#0b0b0b", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff", "#ffffff"]
# P_VALUES = [0.10, 0.05, 0.02, 0.01]   # [2026-12-01 replaced (user): only p = 0.01]
# P_DASHES = [(0, (2, 2)), (0, (5, 3)), (0, (9, 3)), (0, (9, 2, 2, 2))]
N_TWINS = [500, 1000, 3000, 6000, 12000]
# [2026-12-01] Figure 2 scenario colours (plot_z_scores_6000_twins.py COLOURS, same order), used for the x tick numbers 1-4
# (SHADE / shade(): unused, from a coloured-box test the user rejected)
COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39"]
SHADE = [0.20, 0.40, 0.60, 0.80, 1.00]                                       # fraction of the scenario colour (rest white), per N
# GREY = [matplotlib.colors.to_hex((1 - 0.8 * f,) * 3) for f in SHADE]   # [2026-12-01 replaced (user): keep the grey boxes; colours only on the 1-4 labels]
GREY = ["#a8a8a8", "#8a8a8a", "#666666", "#3d3d3d", "#141414"]             # box fill, light = few twin pairs (the old greys without the 250 one)
MEDIAN = ["#0b0b0b", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff"]            # median line: black on light, white on dark boxes
P_VALUES = [0.01]                                                            # dashed lines at +-z of the two-sided p-value
P_DASHES = [(0, (5, 3))]


def shade(colour, f):
    """The colour mixed with white: f = 1 the colour itself, f = 0 white."""
    r, g, b = matplotlib.colors.to_rgb(colour)
    return matplotlib.colors.to_hex((1 - f + f * r, 1 - f + f * g, 1 - f + f * b))
SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"]     # order of the paper's figure 2 (plot_v2.ipynb)
# [2026-11-30 replaced (user): the axis labels of the other extended figures (X, Y names; plain "z-score"; gene co-expression; hats on rho_s, rho_Delta)]
# LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n2 states", r"$\mathrm{A,\ B}$" "\n2 states"]
# PLOTS = [("z_rho", r"$z$-score of expression correlation $z_\rho$", "z_rho_effect_n_twin.pdf"),
#          ("z_rho_s", r"$z$-score of twin-shared correlation $z_{\rho_s}$", "z_rho_s_effect_n_twin.pdf"),
#          ("z_rho_Delta", r"$z$-score of twin-difference correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_effect_n_twin.pdf")]
ARROW = r"$\!\rightarrow\!$"                                                 # Arial letters, Computer Modern arrow
# LABELS = ["X, Y", f"X{ARROW}Y", f"X{ARROW}Y\n2 states", "X, Y\n2 states"]   # [2026-12-01 replaced (user): scenario numbers 1-4 + common x label]
LABELS = ["1", "2", "3", "4"]                                               # Figure 2 inference scenarios 1-4
XLABEL = "scenarios"
# [2026-12-01] z_rho label: "z-score of gene co-expression" -> "z-score of co-expression" (user)
PLOTS = [("z_rho", r"z-score of" "\n" r"co-expression $z_\rho$", "z_rho_effect_n_twin.pdf"),
         ("z_rho_s", r"z-score of twin-shared" "\n" r"correlation $z_{\hat{\rho}_s}$", "z_rho_s_effect_n_twin.pdf"),
         ("z_rho_Delta", r"z-score of twin-difference" "\n" r"correlation $z_{\hat{\rho}_\Delta}$", "z_rho_delta_effect_n_twin.pdf")]
# BOX_SPACING = 0.16                                                         # distance between the boxes of one scenario   # [2026-11-17 replaced: 6 boxes]
# BOX_SPACING = 0.14   # [2026-12-01 replaced: 5 boxes again (250 removed)]
BOX_SPACING = 0.16                                                         # distance between the boxes of one scenario

# [2026-11-30] paper size (user): 234 pt wide = one Figure 2 null panel, 189 pt high (a null row); 8 pt axis text, 6 pt legends, 0.5 pt lines;
# the p-value key moved from the right of the axes into a row above them (no room at 234 pt)
plt.rcParams.update({"axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6,
                     "legend.title_fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.linewidth": 0.5})
PAPER_W, PAPER_H = 234.0, 189.0                                    # pt
# PAPER_LEFT, PAPER_RIGHT, PAPER_BOTTOM, PAPER_TOP = 40.0, 4.0, 28.0, 44.0   # [2026-11-30 replaced (user): p-value key one line at the bottom]
# PAPER_LEFT, PAPER_RIGHT, PAPER_BOTTOM, PAPER_TOP = 40.0, 4.0, 40.0, 24.0   # [2026-11-30 replaced: no keys in the plot]
PAPER_LEFT, PAPER_RIGHT, PAPER_BOTTOM, PAPER_TOP = 40.0, 4.0, 28.0, 6.0
PAPER_AX = [PAPER_LEFT / PAPER_W, PAPER_BOTTOM / PAPER_H, (PAPER_W - PAPER_LEFT - PAPER_RIGHT) / PAPER_W, (PAPER_H - PAPER_BOTTOM - PAPER_TOP) / PAPER_H]

figure_data = os.path.join(os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA"), "final_figure_data", "heterogeneity_vs_regulation")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_covariance_decomposition_z_scores.csv"))
# ap.add_argument("--out-dir", default=os.path.join(os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA"), "final_plots", "heterogeneity_vs_regulation"))   # [2026-11-29 replaced: extended figure size_effect]
# ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "n_twins_effect"))      # [2026-11-17]   # [2026-11-29 replaced]
extended = os.path.join(os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA"), "{}", "extended_figures", "size_effect")
ap.add_argument("--out-dir", default=extended.format("final_plots"))
ap.add_argument("--plot-data-dir", default=os.path.join(extended.format("final_figure_data"), "plot_data"))
args = ap.parse_args()
os.makedirs(args.plot_data_dir, exist_ok=True)
os.makedirs(args.out_dir, exist_ok=True)                                    # [2026-11-29] the extended-figure folder may not exist yet

data = pd.read_csv(args.data)
# [2026-10-24] z_rho_delta, q_rho_delta, rho_delta renamed to z_rho_Delta, q_rho_Delta, rho_Delta: csvs written before the rename are read with the new names
data = data.rename(columns=lambda c: c.replace("rho_delta", "rho_Delta"))
missing = [n for n in N_TWINS if not (data.N == n).any()]                  # [2026-11-17]
assert not missing, f"no rows with N = {missing} in {args.data}: rerun analysis_code/twin_covariance_decomposition_z_scores.py"
data[data.scenario.isin(SCENARIOS) & data.N.isin(N_TWINS)].melt(id_vars=["scenario", "rep", "N"], value_vars=[c for c, _, _ in PLOTS],
    var_name="statistic", value_name="value").to_csv(os.path.join(args.plot_data_dir, "z_scores_n_twins_plot_data.csv"), index=False)
P_LINES = [(p, norm.ppf(1 - p / 2), dash) for p, dash in zip(P_VALUES, P_DASHES)]   # (p, |z| threshold, dash pattern)
pd.DataFrame([(p, z) for p, z, _ in P_LINES], columns=["p_two_sided", "abs_z"]).to_csv(os.path.join(args.plot_data_dir, "p_value_lines.csv"), index=False)
# [2026-12-01] variant plots (user): p = 0.05 lines (|z| = 1.96), no axis titles; files *_p005_nolabels.pdf, lines in p_value_lines_p005_nolabels.csv
VARIANT_SUFFIX = "_p005_nolabels"
VARIANT_P_LINES = [(0.05, norm.ppf(1 - 0.05 / 2), (0, (5, 3)))]
pd.DataFrame([(p, z) for p, z, _ in VARIANT_P_LINES], columns=["p_two_sided", "abs_z"]).to_csv(
    os.path.join(args.plot_data_dir, f"p_value_lines{VARIANT_SUFFIX}.csv"), index=False)

SHARED_YLIM = ("z_rho", "z_rho_s")                  # statistics drawn with the same y-axis limits
figures = []
for column, ylabel, pdf_name in PLOTS:
    # fig, ax = plt.subplots(figsize=(13, 6))   # [2026-11-17 replaced: 4 scenarios]
    # fig, ax = plt.subplots(figsize=(11, 6))   # [2026-11-30 replaced: 234 x 189 pt]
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
                             flierprops=dict(marker="o", ms=1.5, mfc="none", mec="#52514e", mew=0.5))   # [2026-11-30] 0.5 pt lines
            box["boxes"][0].set_facecolor(GREY[j])
            # box["boxes"][0].set_facecolor(shade(COLOURS[i], SHADE[j]))   # [2026-12-01 reverted (user): boxes stay grey]
    # for y in (THRESHOLD, -THRESHOLD):   # [2026-11-17 replaced: one line pair per p-value, legend on the right]
    #     ax.axhline(y, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    p_handles = []
    for p, z, dash in P_LINES:
        for y in (z, -z):
            ax.axhline(y, color="#52514e", lw=0.5, ls=dash, zorder=1, gid="p_line")   # [2026-12-01] gid: swapped for the p = 0.05 variant
        p_handles.append(plt.Line2D([], [], color="#52514e", lw=0.5, ls=dash, label=f"p = {p:.2f}"))   # [2026-11-30] short: the key is one row above the axes
    ax.axhline(0, color="#898781", lw=0.5, ls=":", zorder=1)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels(LABELS)
    for tick, colour in zip(ax.get_xticklabels(), COLOURS):                 # [2026-12-01] scenario numbers in the Figure 2 colours (user)
        tick.set_color(colour)
    ax.set_xlabel(XLABEL, labelpad=1.5)                                     # [2026-12-01] common x label (user)
    ax.set_xlim(-0.55, len(SCENARIOS) - 0.45)
    ax.set_ylabel(ylabel)
    # ax.grid(axis="y", color="#e1e0d9", lw=0.4)   # [2026-12-01 removed (user): no grid lines]
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        # ax.spines[side].set_color("#c3c2b7")   # [2026-12-01 replaced (user): black axis lines]
        ax.spines[side].set_color("black")
    # [2026-11-30 replaced: paper size]
    # n_legend = ax.legend(handles=[Patch(fc=GREY[j], ec="#0b0b0b", lw=0.8, label=str(n)) for j, n in enumerate(N_TWINS)], title="number of twin pairs",
    #                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(N_TWINS), frameon=False, columnspacing=1.4, handlelength=1.4)
    # [2026-11-30 replaced (user): the keys are a separate plot (legend_*.pdf, end of the script)]
    # n_legend = ax.legend(handles=[Patch(fc=GREY[j], ec="#0b0b0b", lw=0.5, label=str(n)) for j, n in enumerate(N_TWINS)], title="number of twin pairs",
    #                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(N_TWINS), frameon=False, columnspacing=0.7, handlelength=1.0,
    #                      handletextpad=0.3, borderaxespad=0.1, borderpad=0.1)
    # ax.add_artist(n_legend)                                                # [2026-11-17] second legend: the p-value lines (two-sided)
    # # ax.legend(handles=p_handles, title="two-sided", loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, handlelength=2.6)
    # fig.legend(handles=p_handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(p_handles), frameon=False, columnspacing=0.8,
    #            handlelength=2.0, handletextpad=0.3, borderaxespad=0.1, borderpad=0.1)   # [2026-11-30] two-sided p-value lines: one line at the bottom (user)
    figures.append((column, fig, ax, pdf_name))

# z_rho and z_rho_s are drawn on the same y-axis limits (the union of the two automatic ranges)
shared = [ax.get_ylim() for column, fig, ax, pdf_name in figures if column in SHARED_YLIM]
for column, fig, ax, pdf_name in figures:
    if column in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
    for artist in fig.findobj():                  # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    # fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)   # [2026-11-30] fixed size
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", facecolor="none", edgecolor="none", transparent=True)
    print(pdf_name)
    # [2026-12-01] variant (user): the same plot with the p = 0.05 lines instead of p = 0.01, no axis titles and no scenario labels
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

# [2026-11-30] the keys as a separate plot (user): 2 x the panel width (468 pt); row 1 = number of twin pairs (grey boxes), row 2 = the two-sided p-value
# lines with their |z| (user); each row starts with its title as a text entry (no handle)
LEGEND_W, LEGEND_H = 2 * PAPER_W, 22.0                     # two 6 pt rows
fig = plt.figure(figsize=(LEGEND_W / 72, LEGEND_H / 72))
fig.patch.set_alpha(0)
title_entry = lambda text: plt.Line2D([], [], color="none", label=text)
n_handles = [title_entry("number of twin pairs:")] + [Patch(fc=GREY[j], ec="#0b0b0b", lw=0.5, label=str(n)) for j, n in enumerate(N_TWINS)]
p_handles = [title_entry("two-sided:")] + [plt.Line2D([], [], color="#52514e", lw=0.5, ls=dash, label=f"p = {p:.2f} (|z| = {z:.2f})")
                                           for p, z, dash in P_LINES]
# fig.legend(handles=n_handles, loc="upper center", ...)   # [2026-12-01 replaced: one row, number of twin pairs then the single p-value line]
# fig.legend(handles=p_handles, loc="lower center", ...)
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
