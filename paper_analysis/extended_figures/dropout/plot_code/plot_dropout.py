"""Dropout (Chan et al. / BEELINE procedure, q = 50 % and 70 %): z-scores without and with dropout (extended figure: dropout).

Figure   : extended_figures / dropout.
Produces : final_plots/extended_figures/dropout/
             z_rho_dropout.pdf, z_rho_s_dropout.pdf, z_rho_delta_dropout.pdf
                 the four heterogeneity_vs_regulation scenarios (1-4: X,Y | X->Y | X->Y 2 states | X,Y 2 states), N = 3000 twin pairs at 20 h, 100 systems
             z_rho_cross_dropout.pdf (as binomial_division/z_rho_cross_perfect_binomial.pdf)
                 X,Y and X->Y only; per network six boxes: q = 0, 50, 70 % x the two directions x(t1)->y(t2) / y(t1)->x(t2)
                 (solid / dashed / dotted for q; the y->x boxes with a dash-dot variant); legend_cross_dropout.pdf
             z_rho_cross_xy_dropout.pdf, z_rho_cross_yx_dropout.pdf
                 the six causal_direction_inference scenarios (1-6: X,Y | X->Y | X-|Y | X-|Y & Y-|X | X-|Y & Y->X | X->Y & Y->X), cross-time correlation
                 x(t1) -> y(t2) and y(t1) -> x(t2), 6000 cross clones, t1 = 1 h, t2 = 20 h, 100 systems
           per network three boxes: no dropout (q = 0, solid), q = 50 (dashed), q = 70 (dotted); network names on the x axis and
           the causal_direction_inference colour rule (blue median z > 1.96, red < -1.96, grey otherwise; causal_direction_inference network order);
           dashed grey lines at +-1.96.
Dropout  : per gene and per dataset of MEASURED cells (heterogeneity_vs_regulation: the 2N cells of the scored twin pairs; causal_direction_inference: the 12,000 cells measured at
           each time point), the cells in the lowest q-th percentile are set to 0 with probability q (analysis_code/score_dropout.py; the run
           of record: job 4268798; q = 0 reproduces the shipped tables).
Inputs   : final_figure_data/extended_figures/dropout/analysis_data/{fig2_dropout.csv, fig3_dropout.csv}
Plot data: final_figure_data/extended_figures/dropout/plot_data/dropout_plot_data.csv (statistic, q, scenario, system, value): every plotted value.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), 8 pt axis text, 6 pt legend, 0.5 pt lines,
           unfilled boxes, outliers as small open circles (as plot_code/plot_binomial_division.py of extended_figures/binomial_division).
Usage    : python plot_dropout.py
"""
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from paper_analysis.plot_helpers import figure_style as fs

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
DATA = os.path.join(PROJECT, "final_figure_data", "extended_figures", "dropout")
FIG2_TABLE = os.path.join(DATA, "analysis_data", "fig2_dropout.csv")
FIG3_TABLE = os.path.join(DATA, "analysis_data", "fig3_dropout.csv")
PLOT_DATA = os.path.join(DATA, "plot_data", "dropout_plot_data.csv")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "dropout")

N_TWINS = 3000
FIG2_SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"]
FIG2_COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39"]                                 # heterogeneity_vs_regulation colours
FIG3_SCENARIOS = ["A_B", "A_to_B", "A_and_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A"]   # causal_direction_inference order (plot_z_scores_cross_correlation.py)
FIG3_COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]           # causal_direction_inference colours
Q_SERIES = [(0, "-", "no dropout"), (50, (0, (3, 2)), "dropout $q$ = 50 %"), (70, (0, (1, 1.2)), "dropout $q$ = 70 %")]
# combined cross-time plot (as binomial_division): (statistic, q, line style, legend label); networks X,Y and X->Y only
XY = r"$\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}$"
YX = r"$\hat{\rho}^{\dagger}_{y(t_1) \rightarrow x(t_2)}$"
CROSS_SCENARIOS = ["A_B", "A_to_B"]
CROSS_YLABEL = "z-score of twin\ncross-correlation $z_{\\hat{\\rho}^{\\dagger}}$"
CROSS_SERIES = [("z_rho_cross_xy", 0, "-", f"$q$ = 0: {XY}"), ("z_rho_cross_yx", 0, (0, (6, 2)), f"$q$ = 0: {YX}"),
                ("z_rho_cross_xy", 50, (0, (3, 2)), f"$q$ = 50 %: {XY}"), ("z_rho_cross_yx", 50, (0, (5, 1.5, 1, 1.5)), f"$q$ = 50 %: {YX}"),
                ("z_rho_cross_xy", 70, (0, (1, 1.2)), f"$q$ = 70 %: {XY}"), ("z_rho_cross_yx", 70, (0, (4, 1.5, 1, 1.5, 1, 1.5)), f"$q$ = 70 %: {YX}")]
THRESHOLD = 1.96
# network names on the x axis and the colour rule of the causal_direction_inference plots (user):
# cross-correlation boxes: colour = sign of the median z (blue significantly positive, red significantly negative, grey |median| <= 1.96);
# twin z-score boxes (z_rho, z_rho_s, z_rho_Delta): the heterogeneity_vs_regulation network colour (user 2026-11-29)
ACTIVATION, REPRESSION, NOT_SIGNIFICANT = "#2c52a0", "#d03031", "#8C8C8C"   # causal_direction_inference/plot_code/plot_z_scores_cross_correlation.py
sign_colour = lambda median: ACTIVATION if median > THRESHOLD else (REPRESSION if median < -THRESHOLD else NOT_SIGNIFICANT)
ARROW, REPRESS = r"$\!\rightarrow\!$", r"$\!\dashv\!$"                     # Arial letters, Computer Modern arrows
NETWORK_LABELS = {"A_B (single state)": "X, Y", "A_to_B (single state)": f"X{ARROW}Y", "A_to_B (two states)": f"X{ARROW}Y\n2 states",
                  "A_B (two states)": "X, Y\n2 states", "A_B": "X, Y", "A_to_B": f"X{ARROW}Y", "A_and_B": f"X{ARROW}Y\nY{ARROW}X",
                  "A_rep_B": f"X{REPRESS}Y", "A_and_B_both_repress": f"X{REPRESS}Y\nY{REPRESS}X", "A_rep_B_B_to_A": f"X{REPRESS}Y\nY{ARROW}X"}
PLOTS = [  # (statistic, column of the table, figure, ylabel, pdf)
    # axis labels as heterogeneity_vs_regulation (plain "z-score", gene co-expression for rho, only rho without hat; user)
    ("z_rho", "z_rho", 2, "z-score of gene\nco-expression $z_\\rho$", "z_rho_dropout.pdf"),
    ("z_rho_s", "z_rho_s", 2, "z-score of twin-shared\ncorrelation $z_{\\hat{\\rho}_s}$", "z_rho_s_dropout.pdf"),
    ("z_rho_Delta", "z_rho_Delta", 2, "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$", "z_rho_delta_dropout.pdf"),
    ("z_rho_cross_xy", "z_dag_xy", 3, "z-score of twin cross-correlation\n$z_{\\hat{\\rho}^{\\dagger}_{x(t_1) \\rightarrow y(t_2)}}$", "z_rho_cross_xy_dropout.pdf"),
    ("z_rho_cross_yx", "z_dag_yx", 3, "z-score of twin cross-correlation\n$z_{\\hat{\\rho}^{\\dagger}_{y(t_1) \\rightarrow x(t_2)}}$", "z_rho_cross_yx_dropout.pdf"),
]
# layout (points)
PT = 1 / 72
# the style of the size-effect plots (user): every plot 234 x 189 pt (one heterogeneity_vs_regulation null panel), no key in the plot (separate legend plot)
PANEL_W, PANEL_H, LEGEND_H = 234.0, 125.0, 16.0   # height 125 pt (user 2026-12-09)
LEFT, RIGHT, BOTTOM, TOP = 40.0, 4.0, 28.0, 6.0
AX_H = PANEL_H - BOTTOM - TOP
AX_W = {2: PANEL_W - LEFT - RIGHT, 3: PANEL_W - LEFT - RIGHT}


def long_data():
    """All plotted values as one long table (statistic, q, scenario, system, value) from the heterogeneity_vs_regulation (N = 3000) and causal_direction_inference tables."""
    fig2 = pd.read_csv(FIG2_TABLE)
    fig2 = fig2[fig2.N == N_TWINS]
    fig3 = pd.read_csv(FIG3_TABLE)
    rows = []
    for statistic, column, figure, _, _ in PLOTS:
        t = fig2 if figure == 2 else fig3
        rows.append(pd.DataFrame(dict(statistic=statistic, q=t.q, scenario=t.scenario, system=t.rep, value=t[column])))
    return pd.concat(rows, ignore_index=True)


def box_plot(data, statistic, figure, ylabel, path):
    """One box plot (a statistic): per scenario three boxes for q = 0, 50 and 70 (solid, dashed, dotted), grey lines at +-1.96; saved with exact size."""
    scenarios, colours = (FIG2_SCENARIOS, FIG2_COLOURS) if figure == 2 else (FIG3_SCENARIOS, FIG3_COLOURS)
    ax_w = AX_W[figure]
    W, H = LEFT + ax_w + RIGHT, BOTTOM + AX_H + TOP
    fig = plt.figure(figsize=(W * PT, H * PT))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([LEFT / W, BOTTOM / H, ax_w / W, AX_H / H])
    ax.set_facecolor("none")
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, color="#808080", linewidth=0.5, linestyle=(0, (6, 2)))
    width = 0.8 / len(Q_SERIES)
    for i, (scenario, colour) in enumerate(zip(scenarios, colours)):
        for j, (q, style, _) in enumerate(Q_SERIES):   # (the scenario colour of the loop is no longer used)
            values = data.loc[(data.statistic == statistic) & (data.q == q) & (data.scenario == scenario), "value"].dropna().to_numpy()
            pos = i + 1 + (j - (len(Q_SERIES) - 1) / 2) * width
            box = ax.boxplot(values, positions=[pos], widths=width * 0.8, patch_artist=True, showfliers=True, manage_ticks=False,
                             flierprops=dict(marker="o", markersize=1.5, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=0.5))
            box_colour = sign_colour(float(pd.Series(values).median())) if figure == 3 else colour   # cross-correlation: causal_direction_inference red / blue / grey; twin z: heterogeneity_vs_regulation colour
            box["fliers"][0].set_markeredgecolor(box_colour)
            box["boxes"][0].set(facecolor="none", edgecolor=box_colour, linewidth=0.5, linestyle=style)
            for line in box["whiskers"] + box["caps"] + box["medians"]:
                line.set(color=box_colour, linewidth=0.5, linestyle=style)
    ax.set_xticks(range(1, len(scenarios) + 1), [NETWORK_LABELS[s] for s in scenarios])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(0.4, len(scenarios) + 0.6)
    ax.set_ylabel(ylabel, labelpad=1.5)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_linewidth(0.5)
    for artist in fig.findobj():                                   # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


def cross_box_plot(data, path):
    """Both cross-time directions in one plot (as binomial_division): networks X,Y and X->Y, six boxes each (q x direction), coloured by the causal_direction_inference sign rule."""
    ax_w = AX_W[3]
    W, H = LEFT + ax_w + RIGHT, BOTTOM + AX_H + TOP
    fig = plt.figure(figsize=(W * PT, H * PT))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([LEFT / W, BOTTOM / H, ax_w / W, AX_H / H])
    ax.set_facecolor("none")
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, color="#808080", linewidth=0.5, linestyle=(0, (6, 2)))
    width = 0.8 / len(CROSS_SERIES)
    for i, scenario in enumerate(CROSS_SCENARIOS):
        for j, (statistic, q, style, _) in enumerate(CROSS_SERIES):
            values = data.loc[(data.statistic == statistic) & (data.q == q) & (data.scenario == scenario), "value"].dropna().to_numpy()
            pos = i + 1 + (j - (len(CROSS_SERIES) - 1) / 2) * width
            colour = sign_colour(float(pd.Series(values).median()))
            box = ax.boxplot(values, positions=[pos], widths=width * 0.8, patch_artist=True, showfliers=True, manage_ticks=False,
                             flierprops=dict(marker="o", markersize=1.5, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=0.5))
            box["boxes"][0].set(facecolor="none", edgecolor=colour, linewidth=0.5, linestyle=style)
            for line in box["whiskers"] + box["caps"] + box["medians"]:
                line.set(color=colour, linewidth=0.5, linestyle=style)
    ax.set_xticks(range(1, len(CROSS_SCENARIOS) + 1), [NETWORK_LABELS[s] for s in CROSS_SCENARIOS])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(0.4, len(CROSS_SCENARIOS) + 0.6)
    ax.set_ylabel(CROSS_YLABEL, labelpad=1.5)
    for artist in fig.findobj():                                   # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


def legend_plot(handles, path, ncol):
    """The key as a separate plot, 2 x the panel width, one row (paper_analysis.plot_helpers.figure_style.save_legend_row)."""
    fs.save_legend_row(handles, path, 2 * PANEL_W * PT, LEGEND_H * PT, ncol)


def main():
    """Save the plot data, every box plot and the legend."""
    os.makedirs(os.path.dirname(PLOT_DATA), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    data = long_data()
    data.to_csv(PLOT_DATA, index=False)                            # exactly what is plotted
    for statistic, _, figure, ylabel, pdf in PLOTS:
        box_plot(data, statistic, figure, ylabel, os.path.join(OUT_DIR, pdf))
    cross_box_plot(data, os.path.join(OUT_DIR, "z_rho_cross_dropout.pdf"))
    legend_plot([Line2D([], [], color="black", linewidth=0.5, linestyle=s, label=label) for _, _, s, label in CROSS_SERIES],
                os.path.join(OUT_DIR, "legend_cross_dropout.pdf"), ncol=len(CROSS_SERIES))
    legend_plot([Line2D([], [], color="black", linewidth=0.5, linestyle=s, label=label) for _, s, label in Q_SERIES],
                os.path.join(OUT_DIR, "legend_dropout.pdf"), ncol=len(Q_SERIES))


if __name__ == "__main__":
    main()
