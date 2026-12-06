"""Effect of the number of cross clones on the cross-time correlation z-scores of the six Figure 3 scenarios (extended figure: size effect).

Figure   : extended_figures / size_effect (companion of plot_n_twins_effect.py: same layout, same numbers N, same p-value lines).
Produces : final_plots/extended_figures/size_effect/z_rho_cross_xy_effect_n_clones.pdf   z of rho_dag X(t1) -> Y(t2)
           final_plots/extended_figures/size_effect/z_rho_cross_yx_effect_n_clones.pdf   z of rho_dag Y(t1) -> X(t2)
           (x = scenario, within each scenario one box per number of cross clones N, 100 systems; shaded greyscale, light = few, dark = many).
Input    : final_figure_data/extended_figures/size_effect/analysis_data/cross_correlation_n_clones.csv (made by
           analysis_code/cross_correlation_n_clones.py); columns scenario, rep, N, z_dag_xy, z_dag_yx. No analysis is done here.
Plot data: final_figure_data/extended_figures/size_effect/plot_data/z_cross_n_clones_plot_data.csv (scenario, rep, N, statistic, value) and
           p_value_lines.csv (shared with plot_n_twins_effect.py: the same four lines).
Labels   : X = gene 1 (A), Y = gene 2 (B); cross-time correlation written as in the paper, rho-hat-dagger with the subscript X(t1) -> Y(t2).
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), as plot_n_twins_effect.py.
Usage    : python plot_n_clones_effect_cross_correlation.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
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
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[4] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12, "legend.title_fontsize": 12})

# N_CLONES = [250, 500, 1000, 3000, 6000, 12000]   # [2026-12-01 replaced (user): 250 removed, as plot_n_twins_effect.py]
# GREY = ["#c6c6c6", "#a8a8a8", "#8a8a8a", "#666666", "#3d3d3d", "#141414"]
# MEDIAN = ["#0b0b0b", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff", "#ffffff"]
N_CLONES = [500, 1000, 3000, 6000, 12000]                                    # the numbers of plot_n_twins_effect.py
GREY = ["#a8a8a8", "#8a8a8a", "#666666", "#3d3d3d", "#141414"]             # box fill, light = few clones (the greys of plot_n_twins_effect.py)
MEDIAN = ["#0b0b0b", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff"]            # median line: black on light, white on dark boxes
# P_VALUES = [0.10, 0.05, 0.02, 0.01]   # [2026-12-01 replaced (user): only p = 0.01, as plot_n_twins_effect.py]
# P_DASHES = [(0, (2, 2)), (0, (5, 3)), (0, (9, 3)), (0, (9, 2, 2, 2))]
P_VALUES = [0.01]                                                            # dashed lines at +-z of the two-sided p-value
P_DASHES = [(0, (5, 3))]                                                     # the dash of plot_n_twins_effect.py
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]   # Figure 3 order
# [2026-11-30] tight arrows (X$\!\rightarrow\!$Y), as the other extended plots; the six names nearly touched at 234 pt
LABELS = ["X, Y", r"X$\!\rightarrow\!$Y", r"X$\!\dashv\!$Y", r"X$\!\dashv\!$Y" "\n" r"Y$\!\dashv\!$X", r"X$\!\dashv\!$Y" "\n" r"Y$\!\rightarrow\!$X",
          r"X$\!\rightarrow\!$Y" "\n" r"Y$\!\rightarrow\!$X"]                   # Arial letters, Computer Modern arrows
# [2026-11-30 replaced (user): the axis labels of the other extended figures (plain "z-score", twin cross-correlation, lowercase x(t1) -> y(t2))]
# SUB_XY = r"\mathregular{X}(t_1) \rightarrow \mathregular{Y}(t_2)"
# SUB_YX = r"\mathregular{Y}(t_1) \rightarrow \mathregular{X}(t_2)"
# PLOTS = [("z_dag_xy", rf"$z$-score of cross-time correlation $z_{{\hat{{\rho}}^{{\dagger}}_{{{SUB_XY}}}}}$", "z_rho_cross_xy_effect_n_clones.pdf"),
#          ("z_dag_yx", rf"$z$-score of cross-time correlation $z_{{\hat{{\rho}}^{{\dagger}}_{{{SUB_YX}}}}}$", "z_rho_cross_yx_effect_n_clones.pdf")]
SUB_XY = r"x(t_1) \rightarrow y(t_2)"
SUB_YX = r"y(t_1) \rightarrow x(t_2)"
PLOTS = [("z_dag_xy", rf"z-score of twin" "\n" rf"cross-correlation $z_{{\hat{{\rho}}^{{\dagger}}_{{{SUB_XY}}}}}$", "z_rho_cross_xy_effect_n_clones.pdf"),
         ("z_dag_yx", rf"z-score of twin" "\n" rf"cross-correlation $z_{{\hat{{\rho}}^{{\dagger}}_{{{SUB_YX}}}}}$", "z_rho_cross_yx_effect_n_clones.pdf")]
# BOX_SPACING = 0.14   # [2026-12-01 replaced: 5 boxes (250 removed), as plot_n_twins_effect.py]
BOX_SPACING = 0.16                                                           # distance between the boxes of one scenario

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

extended = os.path.join(os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA"), "{}", "extended_figures", "size_effect")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(extended.format("final_figure_data"), "analysis_data", "cross_correlation_n_clones.csv"))
ap.add_argument("--out-dir", default=extended.format("final_plots"))
ap.add_argument("--plot-data-dir", default=os.path.join(extended.format("final_figure_data"), "plot_data"))
args = ap.parse_args()
os.makedirs(args.plot_data_dir, exist_ok=True)
os.makedirs(args.out_dir, exist_ok=True)

data = pd.read_csv(args.data)
missing = [n for n in N_CLONES if not (data.N == n).any()]
assert not missing, f"no rows with N = {missing} in {args.data}: rerun analysis_code/cross_correlation_n_clones.py"
data[data.scenario.isin(SCENARIOS) & data.N.isin(N_CLONES)].melt(id_vars=["scenario", "rep", "N"], value_vars=[c for c, _, _ in PLOTS],
    var_name="statistic", value_name="value").to_csv(os.path.join(args.plot_data_dir, "z_cross_n_clones_plot_data.csv"), index=False)
P_LINES = [(p, norm.ppf(1 - p / 2), dash) for p, dash in zip(P_VALUES, P_DASHES)]   # (p, |z| threshold, dash pattern)
pd.DataFrame([(p, z) for p, z, _ in P_LINES], columns=["p_two_sided", "abs_z"]).to_csv(os.path.join(args.plot_data_dir, "p_value_lines.csv"), index=False)
# [2026-12-01] variant plots (user): p = 0.05 lines (|z| = 1.96), no axis titles or labels; files *_p005_nolabels.pdf,
# lines in p_value_lines_p005_nolabels.csv (shared with plot_n_twins_effect.py: the same line)
VARIANT_SUFFIX = "_p005_nolabels"
VARIANT_P_LINES = [(0.05, norm.ppf(1 - 0.05 / 2), (0, (5, 3)))]
pd.DataFrame([(p, z) for p, z, _ in VARIANT_P_LINES], columns=["p_two_sided", "abs_z"]).to_csv(
    os.path.join(args.plot_data_dir, f"p_value_lines{VARIANT_SUFFIX}.csv"), index=False)

figures = []
for column, ylabel, pdf_name in PLOTS:
    # fig, ax = plt.subplots(figsize=(14, 6))   # [2026-11-30 replaced: 234 x 189 pt]
    fig = plt.figure(figsize=(PAPER_W / 72, PAPER_H / 72))
    ax = fig.add_axes(PAPER_AX)                              # six scenarios (the Figure 2 plot: four, 11 in wide)
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    for i, scenario in enumerate(SCENARIOS):
        for j, n in enumerate(N_CLONES):
            values = data.loc[(data.scenario == scenario) & (data.N == n), column].dropna().values
            position = i + (j - (len(N_CLONES) - 1) / 2) * BOX_SPACING
            box = ax.boxplot(values, positions=[position], widths=BOX_SPACING * 0.88, patch_artist=True, showfliers=True,
                             medianprops=dict(color=MEDIAN[j], lw=0.5), whiskerprops=dict(color="#0b0b0b", lw=0.5),
                             capprops=dict(color="#0b0b0b", lw=0.5), boxprops=dict(color="#0b0b0b", lw=0.5),
                             flierprops=dict(marker="o", ms=1.5, mfc="none", mec="#52514e", mew=0.5))   # [2026-11-30] 0.5 pt lines
            box["boxes"][0].set_facecolor(GREY[j])
    p_handles = []
    for p, z, dash in P_LINES:
        for y in (z, -z):
            ax.axhline(y, color="#52514e", lw=0.5, ls=dash, zorder=1, gid="p_line")   # [2026-12-01] gid: swapped for the p = 0.05 variant
        p_handles.append(plt.Line2D([], [], color="#52514e", lw=0.5, ls=dash, label=f"p = {p:.2f}"))   # [2026-11-30] short: the key is one row above the axes
    ax.axhline(0, color="#898781", lw=0.5, ls=":", zorder=1)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels(LABELS)
    ax.set_xlim(-0.55, len(SCENARIOS) - 0.45)
    ax.set_ylabel(ylabel)
    # ax.grid(axis="y", color="#e1e0d9", lw=0.4)   # [2026-12-01 removed (user): no grid lines, as plot_n_twins_effect.py]
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        # ax.spines[side].set_color("#c3c2b7")   # [2026-12-01 replaced (user): black axis lines]
        ax.spines[side].set_color("black")
    # [2026-11-30 replaced: paper size]
    # n_legend = ax.legend(handles=[Patch(fc=GREY[j], ec="#0b0b0b", lw=0.8, label=str(n)) for j, n in enumerate(N_CLONES)], title="number of cross clones",
    #                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(N_CLONES), frameon=False, columnspacing=1.4, handlelength=1.4)
    # [2026-11-30 replaced (user): the keys are a separate plot (legend_*.pdf, end of the script)]
    # n_legend = ax.legend(handles=[Patch(fc=GREY[j], ec="#0b0b0b", lw=0.5, label=str(n)) for j, n in enumerate(N_CLONES)], title="number of cross clones",
    #                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(N_CLONES), frameon=False, columnspacing=0.7, handlelength=1.0,
    #                      handletextpad=0.3, borderaxespad=0.1, borderpad=0.1)
    # ax.add_artist(n_legend)                                              # second legend: the p-value lines (two-sided)
    # # ax.legend(handles=p_handles, title="two-sided", loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, handlelength=2.6)
    # fig.legend(handles=p_handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(p_handles), frameon=False, columnspacing=0.8,
    #            handlelength=2.0, handletextpad=0.3, borderaxespad=0.1, borderpad=0.1)   # [2026-11-30] two-sided p-value lines: one line at the bottom (user)
    figures.append((column, fig, ax, pdf_name))

# both directions on the same y-axis limits (the union of the two automatic ranges), so they can be compared
limits = [ax.get_ylim() for _, _, ax, _ in figures]
for column, fig, ax, pdf_name in figures:
    ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    for artist in fig.findobj():                  # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    # fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)   # [2026-11-30] fixed size
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", facecolor="none", edgecolor="none", transparent=True)
    print(pdf_name)
    # [2026-12-01] variant (user), as plot_n_twins_effect.py: p = 0.05 lines instead of p = 0.01, no axis titles and no network labels
    # (y tick numbers kept), same page size; <name>_p005_nolabels.pdf
    for line in [a for a in ax.get_lines() if a.get_gid() == "p_line"]:
        line.remove()
    for p, z, dash in VARIANT_P_LINES:
        for y in (z, -z):
            ax.axhline(y, color="#52514e", lw=0.5, ls=dash, zorder=1, clip_on=False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=2)                                      # x tick marks at the network centres (user)
    variant_name = pdf_name.replace(".pdf", VARIANT_SUFFIX + ".pdf")
    fig.savefig(os.path.join(args.out_dir, variant_name), format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(variant_name)

# [2026-11-30] the keys as a separate plot (user): 2 x the panel width (468 pt); row 1 = number of cross clones (grey boxes), row 2 = the two-sided p-value
# lines with their |z| (user); each row starts with its title as a text entry (no handle)
LEGEND_W, LEGEND_H = 2 * PAPER_W, 22.0                     # two 6 pt rows
fig = plt.figure(figsize=(LEGEND_W / 72, LEGEND_H / 72))
fig.patch.set_alpha(0)
title_entry = lambda text: plt.Line2D([], [], color="none", label=text)
n_handles = [title_entry("number of cross clones:")] + [Patch(fc=GREY[j], ec="#0b0b0b", lw=0.5, label=str(n)) for j, n in enumerate(N_CLONES)]
p_handles = [title_entry("two-sided:")] + [plt.Line2D([], [], color="#52514e", lw=0.5, ls=dash, label=f"p = {p:.2f} (|z| = {z:.2f})")
                                           for p, z, dash in P_LINES]
# fig.legend(handles=n_handles, loc="upper center", ...)   # [2026-12-01 replaced (user): one row, as legend_effect_n_twin.pdf]
# fig.legend(handles=p_handles, loc="lower center", ...)
LEGEND_H = 12.0                                             # one 6 pt row
fig.set_size_inches(LEGEND_W / 72, LEGEND_H / 72)
fig.legend(handles=n_handles + [title_entry("")] + p_handles, loc="center", bbox_to_anchor=(0.5, 0.5), ncol=len(n_handles) + 1 + len(p_handles),
           frameon=False, columnspacing=0.8, handlelength=1.2, handletextpad=0.3, borderaxespad=0.1, borderpad=0.1)
for artist in fig.findobj():
    if hasattr(artist, "set_clip_on"):
        artist.set_clip_on(False)
fig.savefig(os.path.join(args.out_dir, "legend_effect_n_clones.pdf"), format="pdf", facecolor="none", edgecolor="none", transparent=True)
plt.close(fig)
print("legend_effect_n_clones.pdf")
