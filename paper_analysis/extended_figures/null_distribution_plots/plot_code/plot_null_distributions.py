"""Histograms of the numerical nulls with the analytical null curve and the observed value (extended figure: null distributions).

Figure   : extended_figures / null_distribution_plots.
Produces : final_plots/extended_figures/null_distribution_plots/null_distribution_<metric>.pdf, one per metric
           (rho, rho_s, rho_Delta, rho_cross_xy = X(t1)->Y(t2), rho_cross_yx = Y(t1)->X(t2)), one 105.6 pt panel per scenario:
           rho / rho_s / rho_Delta: the four heterogeneity_vs_regulation scenarios (X, Y | X -> Y | X -> Y, 2 states | X, Y, 2 states; 431.4 pt row);
           rho_cross: the three causal_direction_inference scenarios (X, Y | X -> Y | X -| Y; 322.8 pt row). X = gene 1, Y = gene 2 (labels X / Y, user 2026-11-29).
           Above each panel a framed legend: scenario, observed value, threshold, analytical z and shuffle z.

Panel    : grey bars    the null draws (number of draws per bin; bin width = sigma / BINS_PER_SIGMA)
           black curve  the analytical null Normal(0, sigma) scaled to counts: n_shuffles x bin width x pdf(x; 0, sigma), so the curve
                        sits on the bar tops when the analytical sigma is right
           solid line   the observed value of the same system (scenario colour), with its z = observed / sigma written in the panel
           dashed lines +-1.96 x sigma (p < 0.05 two-sided) for every statistic, as the heterogeneity_vs_regulation plots (before: 2.326 for rho_s, the package's classification cut-off)
           sigma is the package's analytical SD (variance="exact"): sigma_rho, sigma_rho_s, the exact sigma_D and 1 / sqrt(N_cross - 1).
Input    : final_figure_data/extended_figures/null_distribution_plots/analysis_data/{null_shuffle_draws.csv, null_summary.csv}
           (made by analysis_code/shuffle_nulls.py). No analysis is done here beyond binning the draws.
Plot data: final_figure_data/extended_figures/null_distribution_plots/plot_data/
             null_histogram_plot_data.csv  scenario, statistic, bin_left, bin_right, count
             null_curve_plot_data.csv      scenario, statistic, x, expected_count
             null_lines_plot_data.csv      scenario, statistic, replicate, observed, z_analytical, z_shuffle, sigma, null_mean, null_sd, threshold_z,
                                           threshold_low, threshold_high,
                                           n_shuffles, bin_width, sd_ratio (shuffle SD / sigma)
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF); 8 pt axes, 6 pt legend, 0.5 pt lines, square axes.
Requires : numpy, pandas, scipy, matplotlib.
Usage    : python plot_null_distributions.py
"""
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, MultipleLocator
from scipy.stats import norm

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
DATA_DIR = os.path.join(PROJECT, "final_figure_data", "extended_figures", "null_distribution_plots")
ANALYSIS_DIR, PLOT_DATA_DIR = os.path.join(DATA_DIR, "analysis_data"), os.path.join(DATA_DIR, "plot_data")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "null_distribution_plots")

FIG2_SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"]   # heterogeneity_vs_regulation order = inference scenarios 1, 2, 3, 4
FIG3_SCENARIOS = ["A_B", "A_to_B", "A_rep_B"]
SCENARIOS = FIG2_SCENARIOS + FIG3_SCENARIOS
COLOURS = {"A_B (single state)": "#bc2462", "A_to_B (single state)": "#754c29", "A_to_B (two states)": "#006838", "A_B (two states)": "#ee8d39",
           "A_B": "#bc2462", "A_to_B": "#754c29", "A_rep_B": "#ee8d39"}          # the colours of the heterogeneity_vs_regulation and causal_direction_inference plots
#                    "A_B": "A, B", "A_to_B": r"A $\rightarrow$ B", "A_rep_B": r"A $\dashv$ B"}   # Arial letters, CM arrows
SCENARIO_LABELS = {"A_B (single state)": "X, Y", "A_to_B (single state)": r"X $\rightarrow$ Y",
                   "A_to_B (two states)": r"X $\rightarrow$ Y, 2 states", "A_B (two states)": "X, Y, 2 states",
                   "A_B": "X, Y", "A_to_B": r"X $\rightarrow$ Y", "A_rep_B": r"X $\dashv$ Y"}   # Arial letters, CM arrows
STATISTICS = ["rho", "rho_s", "rho_Delta", "rho_cross_xy", "rho_cross_yx"]
METRIC_SCENARIOS = {"rho": FIG2_SCENARIOS, "rho_s": FIG2_SCENARIOS, "rho_Delta": FIG2_SCENARIOS,
                    "rho_cross_xy": FIG3_SCENARIOS, "rho_cross_yx": FIG3_SCENARIOS}
#            "rho_cross_yx": r"$\hat{\rho}^{\dagger}$  B($t_1$) $\rightarrow$ A($t_2$)"}
# # 
#            "rho_cross_yx": r"$\hat{\rho}^{\dagger}$  Y($t_1$) $\rightarrow$ X($t_2$)"}
XLABELS = {"rho": r"$\hat{\rho}$", "rho_s": r"$\hat{\rho}_s$", "rho_Delta": r"$\hat{\rho}_\Delta$",
           "rho_cross_xy": r"$\hat{\rho}^{\dagger}_{\mathregular{X}(t_1) \rightarrow \mathregular{Y}(t_2)}$",
           "rho_cross_yx": r"$\hat{\rho}^{\dagger}_{\mathregular{Y}(t_1) \rightarrow \mathregular{X}(t_2)}$"}
THRESHOLD_Z = {"rho": 1.96, "rho_s": 1.96, "rho_Delta": 1.96, "rho_cross_xy": 1.96, "rho_cross_yx": 1.96}   # +-1.96 sigma = p < 0.05 two-sided, as in heterogeneity_vs_regulation
BINS_PER_SIGMA = 5
BAR_COLOUR = "#c8c8c8"
BAR_EDGE = 0.25  # black outline of every bar (pt; user)
Y_HEADROOM = 1.15  # y range = 1.15 x the highest bar or curve (the text is now above the axes)
TEXT_GAP = 3.0                                # pt between the axes and the framed legend above it
FRAME_COLOUR = "#a0a0a0"                      # frame of the panel legends (light grey, as in the reference figure)
SYMBOLS = {"rho": r"$\hat{\rho}$", "rho_s": r"$\hat{\rho}_s$", "rho_Delta": r"$\hat{\rho}_\Delta$",
           "rho_cross_xy": r"$\hat{\rho}^{\dagger}_{\mathregular{X}(t_1) \rightarrow \mathregular{Y}(t_2)}$", "rho_cross_yx": r"$\hat{\rho}^{\dagger}_{\mathregular{Y}(t_1) \rightarrow \mathregular{X}(t_2)}$"}
EDGE = 0.08                                   # x ticks closer than 8% of the range to an axis edge are dropped (labels stay inside the panel)
Y_TICK_STEP = 300                             # y ticks 0, 300, 600, 900 (10,000 shuffles, peak ~800 at sigma / 5 bins)
LINE_TOP = 0.84                               # vertical lines stop below the z text (fraction of the axes height)

# layout in points: 105.6 pt slots with 3 pt gaps (the 540 pt / 5-panel paper grid); each slot holds its tick numbers and labels
PT = 1 / 72
SLOT_W, GAP = 105.6, 3.0
LEFT, AX = 29.0, 73.0                         # y tick numbers + y label inside the slot, then a square axes box
BOTTOM, TOP = 24.0, 66.0                      # x tick numbers + x label below; scenario + two z lines, then the legend, above
ROW_H = BOTTOM + AX + TOP

# 2 x 2 layout (points) and plain rho symbols (no hat; user), cross subscript x(t1) -> y(t2) in the paper's lowercase notation
GRID_TOTAL_W = 500.0                                # total plot width (user)
GRID_LEFT, GRID_HGAP, GRID_VGAP, GRID_RIGHT = 34.0, 30.0, 30.0, 6.0   # HGAP 30: room for the right column's y tick numbers
GRID_AX = (GRID_TOTAL_W - GRID_LEFT - GRID_HGAP - GRID_RIGHT) / 2      # square panels: 215 pt
GRID_TOP, GRID_BOTTOM = 16.0, 24.0                 # figure legend above; x tick numbers + x label below the lower row
GRID_W = GRID_LEFT + 2 * GRID_AX + GRID_HGAP + GRID_RIGHT
GRID_H = GRID_TOP + 2 * GRID_AX + GRID_VGAP + GRID_BOTTOM
GRID_HEADROOM = 1.75                               # y range = 1.75 x the highest bar or curve: the framed box sits above the histogram
GRID_SYMBOLS = {"rho": r"$\rho$", "rho_s": r"$\hat{\rho}_s$", "rho_Delta": r"$\hat{\rho}_\Delta$",  # only rho without hat (user)
                "rho_cross_xy": r"$\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}$", "rho_cross_yx": r"$\hat{\rho}^{\dagger}_{y(t_1) \rightarrow x(t_2)}$"}
# rho x label: "gene co-expression" -> "co-expression" (user)
GRID_XLABELS = {"rho": r"co-expression $\rho$", "rho_s": r"twin-shared correlation $\hat{\rho}_s$",
                "rho_Delta": r"twin-difference correlation $\hat{\rho}_\Delta$",
                "rho_cross_xy": r"twin cross-correlation $\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}$",
                "rho_cross_yx": r"twin cross-correlation $\hat{\rho}^{\dagger}_{y(t_1) \rightarrow x(t_2)}$"}
GRID_Y_TICKS = [0, 300, 600, 900]

# reference layout (user's example figure): 500 pt wide, ~185 pt high, 2 x 2 panels; per row: title, axes, tick numbers + x label
REF_W, REF_H = 500.0, 185.0
REF_LEFT, REF_HGAP, REF_RIGHT = 34.0, 30.0, 6.0
REF_AX_W = (REF_W - REF_LEFT - REF_HGAP - REF_RIGHT) / 2             # 215 pt
REF_TITLE, REF_BELOW, REF_ROW_GAP = 11.0, 24.0, 4.0                    # title above, tick numbers + x label below, gap between the rows
REF_ROW = (REF_H - REF_ROW_GAP) / 2                                    # height of one row incl. its title and x label
REF_AX_H = REF_ROW - REF_TITLE - REF_BELOW                             # ~59.5 pt
REF_BOX_PT = 32.0                                                      # height kept free above the histogram for the three-line box (pt)
REF_HEADROOM = 2.0                                                     # y range = 2 x the highest bar or curve: room for the box
REF_Y_TICKS = [0, 400, 800]
# per metric (user): rho = scenarios 1-4 in 2 x 2, 189 pt per row; rho_s = scenarios 2-4 in one row; rho_Delta = scenarios 3, 4 in
#               "rho_cross_yx": dict(panels=[0, 1, 2], rows=1, cols=3, height=185.0)}
# one row height for every row (title 11 + axes 105 + ticks/x label 24 pt): rho 284 + rho_s 140 + rho_Delta 140 = 564 pt,
# fits the ~500 x 680 pt text block of an A4 page with room for panel letters and the legend (user)
# every step one row, 170 pt each: rho + rho_s + rho_Delta = 510 pt (+ gaps) on one A4 page (user)
REF_ROW_H = 170.0
REF_LAYOUT = {"rho": dict(panels=[0, 1, 2, 3], rows=1, cols=4, height=REF_ROW_H),
              "rho_s": dict(panels=[1, 2, 3], rows=1, cols=3, height=REF_ROW_H),
              "rho_Delta": dict(panels=[2, 3], rows=1, cols=2, height=REF_ROW_H),
              "rho_cross_xy": dict(panels=[0, 1, 2], rows=1, cols=3, height=REF_ROW_H),
              "rho_cross_yx": dict(panels=[0, 1, 2], rows=1, cols=3, height=REF_ROW_H)}
REF_TITLES = {s: ["Scenario 1", "Scenario 2", "Scenario 3", "Scenario 4"] for s in ("rho", "rho_s", "rho_Delta")}   # heterogeneity_vs_regulation scenarios 1-4
REF_TITLES.update({s: ["X, Y", r"X$\!\rightarrow\!$Y", r"X$\!\dashv\!$Y"] for s in ("rho_cross_xy", "rho_cross_yx")})   # causal_direction_inference networks


def histogram(values, sigma):
    """Bins of width sigma / BINS_PER_SIGMA, centred on 0 and covering every draw."""
    width = sigma / BINS_PER_SIGMA
    k = int(np.ceil(np.max(np.abs(values)) / width + 0.5))
    edges = (np.arange(-k, k + 1) - 0.5) * width
    counts, _ = np.histogram(values, bins=edges)
    return edges, counts, width


def main():
    """Save the plot data (histograms, normal curves, lines) and draw one panel per statistic and scenario: histogram of the null draws with the analytical normal curve."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DATA_DIR, exist_ok=True)
    draws = pd.read_csv(os.path.join(ANALYSIS_DIR, "null_shuffle_draws.csv"))
    summary = pd.read_csv(os.path.join(ANALYSIS_DIR, "null_summary.csv")).set_index(["scenario", "statistic"])

    # plot data: exactly what is drawn
    hist_rows, curve_rows, line_rows = [], [], []
    for stat in STATISTICS:
        for scenario in METRIC_SCENARIOS[stat]:
            s = summary.loc[(scenario, stat)]
            values = draws.loc[(draws.scenario == scenario) & (draws.statistic == stat), "value"].to_numpy()
            sigma, n = float(s.sigma_analytical), len(values)
            edges, counts, width = histogram(values, sigma)
            hist_rows.append(pd.DataFrame(dict(scenario=scenario, statistic=stat, bin_left=edges[:-1], bin_right=edges[1:], count=counts)))
            x = np.linspace(edges[0], edges[-1], 400)
            curve_rows.append(pd.DataFrame(dict(scenario=scenario, statistic=stat, x=x, expected_count=n * width * norm.pdf(x, 0, sigma))))
            t = THRESHOLD_Z[stat]
            line_rows.append(dict(scenario=scenario, statistic=stat, replicate=s.replicate, observed=s.observed, z_analytical=s.z_analytical,
                                  null_method=s.get("null_method", "unspecified"), z_shuffle=s.z_shuffle, sigma=sigma, null_mean=s.null_mean, null_sd=s.null_sd, threshold_z=t,
                                  threshold_low=-t * sigma, threshold_high=t * sigma, n_shuffles=n, bin_width=width, sd_ratio=s.sd_ratio))
    hist, curve, lines = pd.concat(hist_rows, ignore_index=True), pd.concat(curve_rows, ignore_index=True), pd.DataFrame(line_rows)
    hist.to_csv(os.path.join(PLOT_DATA_DIR, "null_histogram_plot_data.csv"), index=False)
    curve.to_csv(os.path.join(PLOT_DATA_DIR, "null_curve_plot_data.csv"), index=False)
    lines.to_csv(os.path.join(PLOT_DATA_DIR, "null_lines_plot_data.csv"), index=False)

    #
    # plots: one PDF per metric; rho / rho_s / rho_Delta = the four heterogeneity_vs_regulation scenarios, rho_cross = the three causal_direction_inference scenarios.
    # Each panel: scenario, analytical z and shuffle z written above the axes; bars with 0.25 pt black outlines (user).

    # # 2 x 2 grid per metric (rho / rho_s / rho_Delta: the four heterogeneity_vs_regulation scenarios; rho_cross: the three causal_direction_inference scenarios, last

    # layout of the user's reference figure: 2 x 2 panels in 500 x ~185 pt, a centred title above each panel ("Scenario k" for
    # the heterogeneity_vs_regulation scenarios, the network for the causal_direction_inference cross-correlation), inside each panel a framed box (observed value, threshold,
    # analytical null) in the corner away from the observed line; the vertical lines run the full height behind the box.
    for stat in STATISTICS:
        lay = REF_LAYOUT[stat]
        scenarios = [METRIC_SCENARIOS[stat][k] for k in lay["panels"]]
        H, rows, cols = lay["height"], lay["rows"], lay["cols"]
        ax_w = (REF_W - REF_LEFT - (cols - 1) * REF_HGAP - REF_RIGHT) / cols
        ax_h = (H - (rows - 1) * REF_ROW_GAP) / rows - REF_TITLE - REF_BELOW
        row_h = REF_TITLE + ax_h + REF_BELOW
        fig = plt.figure(figsize=(REF_W * PT, H * PT))
        fig.patch.set_alpha(0)
        peak = max(hist.loc[hist.statistic == stat, "count"].max(), curve.loc[curve.statistic == stat, "expected_count"].max())
        y_top = peak / (1 - REF_BOX_PT / ax_h)                         # the highest bar ends REF_BOX_PT below the top: room for the box
        for i, scenario in enumerate(scenarios):
            row, col = divmod(i, cols)
            colour = COLOURS[scenario]
            h = hist[(hist.scenario == scenario) & (hist.statistic == stat)]
            c = curve[(curve.scenario == scenario) & (curve.statistic == stat)]
            l = lines[(lines.scenario == scenario) & (lines.statistic == stat)].iloc[0]
            x0 = REF_LEFT + col * (ax_w + REF_HGAP)
            y0 = H - row * (row_h + REF_ROW_GAP) - REF_TITLE - ax_h             # row 0 at the top, each under its title
            ax = fig.add_axes([x0 / REF_W, y0 / H, ax_w / REF_W, ax_h / H])
            ax.set_facecolor("none")
            ax.bar(h.bin_left, h["count"], width=h.bin_right - h.bin_left, align="edge", color=BAR_COLOUR, edgecolor="black", linewidth=BAR_EDGE)
            ax.plot(c.x, c.expected_count, color="black", linewidth=0.5)
            for x in (l.threshold_low, l.threshold_high):
                ax.axvline(x, color="black", linestyle=(0, (3, 2)), linewidth=0.5)
            ax.axvline(l.observed, color=colour, linewidth=0.75)
            lo, hi = min(h.bin_left.min(), l.observed), max(h.bin_right.max(), l.observed)
            pad = 0.06 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(0, y_top)
            x_lo, x_hi = ax.get_xlim()
            ticks = [t for t in MaxNLocator(4).tick_values(x_lo, x_hi) if x_lo + EDGE * (x_hi - x_lo) <= t <= x_hi - EDGE * (x_hi - x_lo)]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_locator(FixedLocator(REF_Y_TICKS))
            ax.set_xlabel(GRID_XLABELS[stat], labelpad=1.0)
            if col == 0:
                ax.set_ylabel("number of\nnull draws", labelpad=1.5, linespacing=1.0)
            ax.set_title(REF_TITLES[stat][lay["panels"][i]], fontsize=8, pad=2)
            entries = [Line2D([], [], color=colour, linewidth=0.75, label=f"observed {GRID_SYMBOLS[stat]} = {l.observed:.3f}"),
                       Line2D([], [], color="black", linewidth=0.5, linestyle=(0, (3, 2)), label=rf"threshold = $\pm${l.threshold_high:.3f}"),
                       Line2D([], [], color="black", linewidth=0.5, label="analytical null")]
            right = (x_hi - 0.0) > (0.0 - x_lo)                       # box in the upper corner with more room from the null centre (0); lines may run behind it
            legend = ax.legend(handles=entries, loc="upper right" if right else "upper left", fontsize=6, frameon=True, fancybox=False,
                               borderpad=0.3, labelspacing=0.1, handlelength=1.6, handletextpad=0.4, borderaxespad=0.3)
            legend.get_frame().set_linewidth(0.5)
            legend.get_frame().set_edgecolor(FRAME_COLOUR)
            legend.get_frame().set_facecolor("white")                 # opaque: the full-height lines run behind the box
            legend.get_frame().set_alpha(1.0)
            legend.set_zorder(10)
            for side in ("top", "right", "bottom", "left"):
                ax.spines[side].set_linewidth(0.5)
        for artist in fig.findobj():                    # no clips/masks (Illustrator)
            if hasattr(artist, "set_clip_on"):
                artist.set_clip_on(False)
        path = os.path.join(OUT_DIR, f"null_distribution_{stat}.pdf")
        fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)   # fixed page size, no tight box
        plt.close(fig)
        print(path)

if __name__ == "__main__":
    main()
