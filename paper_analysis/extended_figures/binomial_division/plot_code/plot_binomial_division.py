"""Perfect vs binomial division: z-scores of the four Figure 2 scenarios (extended figure: binomial_division).

Figure   : extended_figures / binomial_division.
Produces : final_plots/extended_figures/binomial_division/
             z_rho_perfect_binomial.pdf, z_rho_s_perfect_binomial.pdf, z_rho_delta_perfect_binomial.pdf
                 per scenario two boxes: perfect division (solid) and binomial division (dashed); 100 systems, N = 3000 twin pairs at 20 h
             z_rho_cross_perfect_binomial.pdf
                 per scenario four boxes: perfect x(t1)->y(t2) (solid), perfect y(t1)->x(t2) (long dash), binomial x(t1)->y(t2) (short dash),
                 binomial y(t1)->x(t2) (dash-dot); 6000 cross clones, t1 = 1 h, t2 = 20 h
           x axis: the four Figure 2 networks (X,Y | X->Y | X->Y 2 states | X,Y 2 states), [2026-11-29] network names and the Figure 3 colour
           rule (blue median z > 1.96, red < -1.96, grey otherwise); dashed lines at +-1.96.
Inputs   : perfect twin z-scores  final_figure_data/heterogeneity_vs_regulation/analysis_data/twin_covariance_decomposition_z_scores.csv (shipped)
           binomial twin z-scores final_figure_data/extended_figures/binomial_division/analysis_data/twin_covariance_decomposition_z_scores_binomial.csv
                                  (the final Figure 2 analysis with --simulation-dir .../simulation_data_binomial)
           cross-correlations     final_figure_data/extended_figures/binomial_division/analysis_data/cross_correlation_perfect_binomial.csv
                                  (analysis_code/cross_correlation_perfect_binomial.py)
Plot data: final_figure_data/extended_figures/binomial_division/plot_data/binomial_division_plot_data.csv (statistic, division, direction,
           scenario, system, value): every plotted value.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), 8 pt axis text, 6 pt legend, 0.5 pt lines,
           unfilled boxes without fill, outliers as small open circles (as the Figure 2 paper plots).
Usage    : python plot_binomial_division.py
"""
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

matplotlib.use("Agg")
HERE = pathlib.Path(__file__).resolve().parent
FONT_DIR = HERE.parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(str(FONT_DIR / font_file))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "mathtext.fontset": "cm", "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.linewidth": 0.5})

PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
FIG2_TABLE = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation", "analysis_data", "twin_covariance_decomposition_z_scores.csv")
DATA = os.path.join(PROJECT, "final_figure_data", "extended_figures", "binomial_division")
BINOMIAL_TABLE = os.path.join(DATA, "analysis_data", "twin_covariance_decomposition_z_scores_binomial.csv")
CROSS_TABLE = os.path.join(DATA, "analysis_data", "cross_correlation_perfect_binomial.csv")
PLOT_DATA = os.path.join(DATA, "plot_data", "binomial_division_plot_data.csv")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "binomial_division")

N_TWINS = 3000
SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"]   # Figure 2 order = scenarios 1-4
COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39"]                                               # Figure 2 colours
THRESHOLD = 1.96
# [2026-11-29] network names on the x axis and the colour rule of the Figure 3 plots (user):
# cross-correlation boxes: colour = sign of the median z (blue significantly positive, red significantly negative, grey |median| <= 1.96);
# twin z-score boxes (z_rho, z_rho_s, z_rho_Delta): the Figure 2 network colour (user 2026-11-29)
ACTIVATION, REPRESSION, NOT_SIGNIFICANT = "#2c52a0", "#d03031", "#8C8C8C"   # causal_direction_inference/plot_code/plot_z_scores_cross_correlation.py
sign_colour = lambda median: ACTIVATION if median > THRESHOLD else (REPRESSION if median < -THRESHOLD else NOT_SIGNIFICANT)
ARROW = r"$\!\rightarrow\!$"                                                  # Arial letters, Computer Modern arrow
NETWORK_LABELS = {"A_B (single state)": "X, Y", "A_to_B (single state)": f"X{ARROW}Y", "A_to_B (two states)": f"X{ARROW}Y\n2 states",
                  "A_B (two states)": "X, Y\n2 states"}
# [2026-11-30] axis labels as Figure 2 (plain "z-score", gene co-expression for rho, only rho without hat; user)
TWIN_PLOTS = [("z_rho", "z-score of gene\nco-expression $z_\\rho$", "z_rho_perfect_binomial.pdf"),
              ("z_rho_s", "z-score of twin-shared\ncorrelation $z_{\\hat{\\rho}_s}$", "z_rho_s_perfect_binomial.pdf"),
              ("z_rho_Delta", "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$", "z_rho_delta_perfect_binomial.pdf")]
CROSS_YLABEL = "z-score of twin\ncross-correlation $z_{\\hat{\\rho}^{\\dagger}}$"
XY = r"$\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}$"
YX = r"$\hat{\rho}^{\dagger}_{y(t_1) \rightarrow x(t_2)}$"
# box series of each plot: (division, direction, line style, legend label)
TWIN_SERIES = [("perfect", None, "-", "perfect"), ("binomial", None, (0, (3, 2)), "binomial")]
CROSS_SERIES = [("perfect", "xy", "-", f"perfect: {XY}"), ("perfect", "yx", (0, (6, 2)), f"perfect: {YX}"),
                ("binomial", "xy", (0, (2, 1.5)), f"binomial: {XY}"), ("binomial", "yx", (0, (5, 1.5, 1, 1.5)), f"binomial: {YX}")]
# layout (points)
PT = 1 / 72
# [2026-11-30] the style of the size-effect plots (user): every plot 234 x 189 pt (one Figure 2 null panel), no key in the plot (separate legend plot)
PANEL_W, PANEL_H, LEGEND_H = 234.0, 189.0, 16.0
LEFT, RIGHT, BOTTOM, TOP = 40.0, 4.0, 28.0, 6.0
AX_W, AX_H = PANEL_W - LEFT - RIGHT, PANEL_H - BOTTOM - TOP
# LEFT, AX_W, RIGHT, BOTTOM, AX_H, TOP = 42.0, 150.0, 6.0, 30.0, 110.0, 38.0   # [2026-11-29] AX_W 120 -> 150: the two "2 states" labels overlapped   # TOP 38 pt: the legend sits above the axes
CROSS_AX_W = 160.0
CROSS_SCENARIOS = ["A_B (single state)", "A_to_B (single state)"]       # [2026-11-30] cross-correlation plot: X, Y and X -> Y only (user)
CROSS_AX_W_TWO = AX_W   # [2026-11-30] was 110
# CROSS_AX_W_TWO = 110.0                                                  # axes width for the two networks
CROSS_TOP = TOP   # [2026-11-30] was 58 (legend above)
# CROSS_TOP = 58.0                                                        # four legend rows above the axes


def long_data():
    perfect = pd.read_csv(FIG2_TABLE)
    binomial = pd.read_csv(BINOMIAL_TABLE)
    rows = []
    for division, table in (("perfect", perfect), ("binomial", binomial)):
        t = table[(table.N == N_TWINS) & table.scenario.isin(SCENARIOS)]
        for column, _, _ in TWIN_PLOTS:
            rows.append(pd.DataFrame(dict(statistic=column, division=division, direction="", scenario=t.scenario, system=t.rep, value=t[column])))
    cross = pd.read_csv(CROSS_TABLE)
    for direction in ("xy", "yx"):
        rows.append(pd.DataFrame(dict(statistic="z_rho_cross", division=cross.division, direction=direction, scenario=cross.scenario,
                                      system=cross.system, value=cross[f"z_dag_{direction}"])))
    return pd.concat(rows, ignore_index=True)


# def box_plot(data, statistic, series, ylabel, ax_w, path):   # [2026-11-30 replaced: network subset and legend layout per plot]
def box_plot(data, statistic, series, ylabel, ax_w, path, scenarios=SCENARIOS, legend_columns=None, top=TOP):
    """scenarios: [2026-11-30] the networks drawn (the cross-correlation plot: X, Y and X -> Y only, user); legend_columns: None = 1 for up
    to 3 entries, else 2; top: space above the axes for the legend (pt)."""
    fig = plt.figure(figsize=((LEFT + ax_w + RIGHT) * PT, (BOTTOM + AX_H + top) * PT))
    fig.patch.set_alpha(0)
    W = LEFT + ax_w + RIGHT
    H = BOTTOM + AX_H + top
    colour_of = dict(zip(SCENARIOS, COLOURS))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, ax_w / W, AX_H / H])
    ax.set_facecolor("none")
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, color="#808080", linewidth=0.5, linestyle=(0, (6, 2)))
    width = 0.8 / len(series)
    for i, scenario in enumerate(scenarios):
        colour = colour_of[scenario]
        for j, (division, direction, style, _) in enumerate(series):
            sel = (data.statistic == statistic) & (data.division == division) & (data.scenario == scenario)
            if direction is not None:
                sel &= data.direction == direction
            values = data.loc[sel, "value"].dropna().to_numpy()
            pos = i + 1 + (j - (len(series) - 1) / 2) * width
            box = ax.boxplot(values, positions=[pos], widths=width * 0.8, patch_artist=True, showfliers=True, manage_ticks=False,
                             flierprops=dict(marker="o", markersize=1.5, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=0.5))
            # colour = sign_colour(float(pd.Series(values).median()))      # [2026-11-29] Figure 3 rule (replaces the scenario colour)   # [2026-11-29 replaced (user): only the cross-correlation]
            box_colour = sign_colour(float(pd.Series(values).median())) if statistic == "z_rho_cross" else colour   # cross-correlation: Figure 3 red / blue / grey; twin z: Figure 2 colour
            box["fliers"][0].set_markeredgecolor(box_colour)
            box["boxes"][0].set(facecolor="none", edgecolor=box_colour, linewidth=0.5, linestyle=style)
            for line in box["whiskers"] + box["caps"] + box["medians"]:
                line.set(color=box_colour, linewidth=0.5, linestyle=style)
    # ax.set_xticks(range(1, len(SCENARIOS) + 1))   # [2026-11-29 replaced: network names (user)]
    # ax.set_xlabel("scenarios", labelpad=1.5)
    ax.set_xticks(range(1, len(scenarios) + 1), [NETWORK_LABELS[s] for s in scenarios])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(0.4, len(scenarios) + 0.6)
    ax.set_ylabel(ylabel, labelpad=1.5)
    # ax.legend(handles=[Line2D([], [], color="black", linewidth=0.5, linestyle=s, label=label) for _, _, s, label in series],   # [2026-11-30 replaced: separate legend plots]
    #           loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, handlelength=2.4, borderaxespad=0.0, labelspacing=0.25,
    #           ncol=legend_columns or (1 if len(series) <= 3 else 2), columnspacing=1.0)   # above the axes
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_linewidth(0.5)
    for artist in fig.findobj():                                   # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


def legend_plot(handles, path, ncol):
    """[2026-11-30] the key as a separate plot (user): 2 x the panel width (468 pt), one row, as the size-effect legends."""
    fig = plt.figure(figsize=(2 * PANEL_W * PT, LEGEND_H * PT))
    fig.patch.set_alpha(0)
    fig.legend(handles=handles, loc="center", ncol=ncol, frameon=False, columnspacing=1.5, handlelength=2.4, handletextpad=0.4,
               borderaxespad=0.0, borderpad=0.1)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


def main():
    os.makedirs(os.path.dirname(PLOT_DATA), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    data = long_data()
    data.to_csv(PLOT_DATA, index=False)                            # exactly what is plotted
    for column, ylabel, pdf in TWIN_PLOTS:
        box_plot(data, column, TWIN_SERIES, ylabel, AX_W, os.path.join(OUT_DIR, pdf))
    # box_plot(data, "z_rho_cross", CROSS_SERIES, CROSS_YLABEL, CROSS_AX_W, os.path.join(OUT_DIR, "z_rho_cross_perfect_binomial.pdf"))   # [2026-11-30 replaced (user): X, Y and X -> Y only]
    box_plot(data, "z_rho_cross", CROSS_SERIES, CROSS_YLABEL, CROSS_AX_W_TWO, os.path.join(OUT_DIR, "z_rho_cross_perfect_binomial.pdf"),
             scenarios=CROSS_SCENARIOS, legend_columns=1, top=CROSS_TOP)
    key = lambda series: [Line2D([], [], color="black", linewidth=0.5, linestyle=s, label=label) for _, _, s, label in series]
    legend_plot(key(TWIN_SERIES), os.path.join(OUT_DIR, "legend_perfect_binomial.pdf"), ncol=len(TWIN_SERIES))
    legend_plot(key(CROSS_SERIES), os.path.join(OUT_DIR, "legend_cross_perfect_binomial.pdf"), ncol=len(CROSS_SERIES))


if __name__ == "__main__":
    main()
