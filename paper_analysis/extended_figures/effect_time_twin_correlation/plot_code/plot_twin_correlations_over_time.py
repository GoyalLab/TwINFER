"""Twin correlations rho, rho_s and rho_Delta against the measurement time after division, for X, Y; X -> Y; X, Y with two states
(extended figure: effect_time_twin_correlation).

Figure   : extended_figures / effect_time_twin_correlation.
Produces : final_plots/extended_figures/effect_time_twin_correlation/twin_correlations_over_time.pdf  (234 x 189 pt, as the other extended plots)
           final_plots/extended_figures/effect_time_twin_correlation/legend_twin_correlations_over_time.pdf  (468 pt wide key)
Plot     : x = time after division [h], y = correlation; one colour per network (Figure 2 colours), line style per statistic (rho solid,
           rho_s dashed, rho_Delta dotted); line = median over the 100 replicates, band = 25-75 % (same colour, light). rho_Delta is undefined at
           0 h (the two sisters are identical at division) and starts at 1 h.
Input    : final_figure_data/extended_figures/effect_time_twin_correlation/analysis_data/twin_correlations_over_time.csv
           (analysis_code/twin_correlations_over_time.py: 3000 twin pairs per replicate, the cells of the Figure 2 analysis)
Plot data: final_figure_data/extended_figures/effect_time_twin_correlation/plot_data/twin_correlations_over_time_plot_data.csv
           (scenario, statistic, time_step, median, q25, q75, n_replicates)
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), 8 pt axis text, 6 pt legend, 0.5 pt lines.
Usage    : python plot_twin_correlations_over_time.py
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
DATA = os.path.join(PROJECT, "final_figure_data", "extended_figures", "effect_time_twin_correlation")
IN_CSV = os.path.join(DATA, "analysis_data", "twin_correlations_over_time.csv")
PLOT_DATA = os.path.join(DATA, "plot_data", "twin_correlations_over_time_plot_data.csv")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "effect_time_twin_correlation")

SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_B (two states)"]
COLOURS = {"A_B (single state)": "#bc2462", "A_to_B (single state)": "#754c29", "A_B (two states)": "#ee8d39"}   # Figure 2 colours
NAMES = {"A_B (single state)": "X, Y", "A_to_B (single state)": r"X$\!\rightarrow\!$Y", "A_B (two states)": "X, Y, 2 states"}
STATISTICS = [("S", "-", r"$\rho$"), ("rho_s", (0, (3, 1.5)), r"$\hat{\rho}_s$"), ("r_delta", (0, (1, 1.2)), r"$\hat{\rho}_\Delta$")]   # column, style, symbol
BAND_ALPHA = 0.18
FILE_TAG = {"A_B (single state)": "X_Y", "A_to_B (single state)": "X_to_Y", "A_B (two states)": "X_Y_two_states"}
# layout (points): the size of the other extended plots
PT = 1 / 72
PANEL_W, PANEL_H, LEGEND_H = 234.0, 189.0, 16.0
LEFT, RIGHT, BOTTOM, TOP = 40.0, 6.0, 28.0, 6.0
TOP = 16.0                                                     # [2026-11-30] room for the network title (one plot per network)


def main():
    os.makedirs(os.path.dirname(PLOT_DATA), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    data = pd.read_csv(IN_CSV)
    rows = []
    for scenario in SCENARIOS:
        for column, _, _ in STATISTICS:
            g = data[data.scenario == scenario].groupby("time_step")[column]
            s = pd.DataFrame(dict(median=g.median(), q25=g.quantile(0.25), q75=g.quantile(0.75), n_replicates=g.count())).reset_index()
            s.insert(0, "statistic", column)
            s.insert(0, "scenario", scenario)
            rows.append(s[s.n_replicates > 0])                     # rho_Delta: no value at 0 h
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(PLOT_DATA, index=False)                         # exactly what is plotted

    # [2026-11-30 replaced (user): one plot per network]
    # fig = plt.figure(figsize=(PANEL_W * PT, PANEL_H * PT))
    # fig.patch.set_alpha(0)
    # ax = fig.add_axes([LEFT / PANEL_W, BOTTOM / PANEL_H, (PANEL_W - LEFT - RIGHT) / PANEL_W, (PANEL_H - BOTTOM - TOP) / PANEL_H])
    # ax.set_facecolor("none")
    # ax.axhline(0, color="#808080", linewidth=0.5, linestyle=(0, (6, 2)))
    # for scenario in SCENARIOS:
    #     for column, style, _ in STATISTICS:
    #         s = summary[(summary.scenario == scenario) & (summary.statistic == column)]
    #         ax.fill_between(s.time_step, s.q25, s.q75, color=COLOURS[scenario], alpha=BAND_ALPHA, linewidth=0)
    #         ax.plot(s.time_step, s["median"], color=COLOURS[scenario], linestyle=style, linewidth=0.75)
    # ax.set_xlim(0, summary.time_step.max())
    # ax.set_xticks(range(0, int(summary.time_step.max()) + 1, 12))
    # ax.set_xlabel("time after division [h]", labelpad=1.5)
    # ax.set_ylabel("twin correlation", labelpad=1.5)
    # for side in ("top", "right", "bottom", "left"):
    #     ax.spines[side].set_linewidth(0.5)
    # for artist in fig.findobj():                                   # no clips/masks (Illustrator)
    #     if hasattr(artist, "set_clip_on"):
    #         artist.set_clip_on(False)
    # path = os.path.join(OUT_DIR, "twin_correlations_over_time.pdf")
    # fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    # plt.close(fig)
    # print(path)
    # [2026-11-30] one plot per network (user): rho, rho_s and rho_Delta of that network on one shared y axis, in the network colour
    for scenario in SCENARIOS:
        fig = plt.figure(figsize=(PANEL_W * PT, PANEL_H * PT))
        fig.patch.set_alpha(0)
        ax = fig.add_axes([LEFT / PANEL_W, BOTTOM / PANEL_H, (PANEL_W - LEFT - RIGHT) / PANEL_W, (PANEL_H - BOTTOM - TOP) / PANEL_H])
        ax.set_facecolor("none")
        ax.axhline(0, color="#808080", linewidth=0.5, linestyle=(0, (6, 2)))
        for column, style, _ in STATISTICS:
            s_ = summary[(summary.scenario == scenario) & (summary.statistic == column)]
            ax.fill_between(s_.time_step, s_.q25, s_.q75, color=COLOURS[scenario], alpha=BAND_ALPHA, linewidth=0)
            ax.plot(s_.time_step, s_["median"], color=COLOURS[scenario], linestyle=style, linewidth=0.75)
        ax.set_xlim(0, summary.time_step.max())
        ax.set_xticks(range(0, int(summary.time_step.max()) + 1, 12))
        ax.set_xlabel("time after division [h]", labelpad=1.5)
        ax.set_ylabel("twin correlation", labelpad=1.5)
        ax.set_title(NAMES[scenario], fontsize=8, pad=2, color=COLOURS[scenario])
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_linewidth(0.5)
        for artist in fig.findobj():                               # no clips/masks (Illustrator)
            if hasattr(artist, "set_clip_on"):
                artist.set_clip_on(False)
        path = os.path.join(OUT_DIR, f"twin_correlations_over_time_{FILE_TAG[scenario]}.pdf")
        fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
        plt.close(fig)
        print(path)

    # the key as a separate plot (as the other extended figures): networks (colour) and statistics (line style), one row
    # handles = ([Line2D([], [], color=COLOURS[s], linewidth=0.75, label=NAMES[s]) for s in SCENARIOS]   # [2026-11-30 replaced: the networks are now separate plots]
    #            + [Line2D([], [], color="black", linewidth=0.75, linestyle=style, label=symbol) for _, style, symbol in STATISTICS])
    handles = [Line2D([], [], color="black", linewidth=0.75, linestyle=style, label=symbol) for _, style, symbol in STATISTICS]
    fig = plt.figure(figsize=(2 * PANEL_W * PT, LEGEND_H * PT))
    fig.patch.set_alpha(0)
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, columnspacing=1.5, handlelength=2.4, handletextpad=0.4,
               borderaxespad=0.0, borderpad=0.1)
    path = os.path.join(OUT_DIR, "legend_twin_correlations_over_time.pdf")
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
