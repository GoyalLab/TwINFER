"""Supplementary figures of the additional benchmark methods.

additional_methods_*    bar = mean over the networks, error bar = standard error, dot = one network, dashed line = random ranking.
                        Two time points (1 h and 20 h): LEAP, SCRIBE, GRISLI and GENIE3 (unjittered), the default GENIE3.
                        The main figures show GENIE3 with jitter, which breaks tied counts.
                        48 hours (names with _48h): the methods that order cells in time. TwINFER uses two time points in both figures.
radar_plots/*_radar     the same data as additional_methods_*, one outline per method, dashed line = random ranking.
                        Real networks: one axis per network. Synthetic networks: one axis per network type (mean over its networks);
                        the axes are numbered as in synthetic_radar_axes_key.pdf of the main benchmark.
line_plots/*_lines      line with dots = one network, coloured by network (real) or network set (synthetic); black = median and interquartile
                        range (25th to 75th percentile) over the networks; dashed line = random ranking.
                        all_methods_*: two time points, the methods of the main figures and the additional ones.
                        additional_methods_48h_*: the same data as the bar plots.
grnvbem_*               Two time points: GRNVBEM against co-expression, one point per network. Open circles: GRNVBEM gave no result in any simulation.
Every figure exists for AUPRC x base rate and, with the ending _topk_f1, for top-k F1.

Input     <data>/plot_data/{additional_methods_two_time_points,additional_methods_48_hours,grnvbem_two_time_points}.csv    written by make_plot_data.py
          <benchmarks>/{synthetic,real}_network/plot_data/replicates_directed.csv    scores of the main methods, for the line plots
Output    final_plots/supplementary_analysis/additional_benchmark_methods/*.pdf, radar_plots/*.pdf and line_plots/*.pdf
          <data>/plot_data/additional_methods_*_radar.csv    plotted values of the radar plots
          <data>/plot_data/*_lines.csv and *_lines_summary.csv    plotted values of the line plots, and their medians and quartiles
Example   source env.sh; python3 plot_additional_methods.py
"""
# %% Imports
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_analysis.benchmarks.real_network.plot_code import plot_radar_real_networks as real_radar
from paper_analysis.benchmarks.synthetic_network.plot_code import plot_radar_synthetic_networks as synthetic_radar
from paper_analysis.plot_helpers import figure_style as fs
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
DATA = ROOT / "final_figure_data/supplementary_analysis/additional_benchmark_methods/plot_data"
BENCHMARKS = ROOT / "final_figure_data/benchmarks"
OUT = ROOT / "final_plots/supplementary_analysis/additional_benchmark_methods"
# For each data set: the ending of the file names, the methods in the order of the bars, and the left and bottom margin in pt.
DATA_SETS = {"two_time_points": ("", ["TwINFER", "co-expression", "LEAP", "SCRIBE", "GRISLI", "GENIE3"], (38, 60)),
             "48_hours": ("_48h", ["TwINFER", "co-expression", "LEAP", "SCRIBE", "SCODE", "GRISLI", "SINGE", "SINCERITIES"], (46, 70))}
NAME = {"GENIE3": "GENIE3 (unjittered)"}                                       # the GENIE3 of the main figures has jitter
COLOR = {"TwINFER": "#C97B2E"}                                                 # TwINFER orange as in the main benchmark figures, the others grey
LINE, PANEL_HEIGHT, BAR = 0.5, 85.0, 118 / 6                                   # line width, height of the bar plots and width per bar in pt
SCATTER_WIDTH, STRIP = 105.6, 0.25                                             # scatter: page width in pt; height of the strip with the failed networks

# Radar plots: TwINFER orange, the other methods from pink to dark purple
RADAR_COLOR = {"TwINFER": "#C97B2E", "co-expression": "#F9B4D4", "LEAP": "#EE86BC", "SCRIBE": "#DB5AA8", "SCODE": "#BE3A9B",
               "GRISLI": "#9C2C94", "SINGE": "#7A2A9A", "SINCERITIES": "#5B2FA0", "GENIE3": "#2E0F4A"}
RADAR_WIDTH = 310.0                                                            # page width in pt, with the legend
RADAR_SIZE = 230.0                                                             # page height in pt, and width without the legend
RADAR_FONT = 6                                                                 # font size in pt

# Line plots
MAIN_NAME = {"SPEARMAN": "co-expression", "GENIE3_JITTER": "GENIE3", "GRNBOOST2": "GRNBoost2", "GENIE3": "GENIE3 (unjittered)"}    # names in the main benchmark tables
ALL_METHODS = ["TwINFER", "co-expression", "GRNBoost2", "PPCOR", "GENIE3", "PIDC", "SCSGL", "SCODE", "LEAP", "SCRIBE", "GRISLI", "GENIE3 (unjittered)"]
NETWORK_COLOR = {"mCAD": "#4477AA", "VSC": "#EE6677", "HSC": "#228833", "GSD": "#8E5BA6", "B_cell_activation": "#66CCEE", "EMT": "#CCBB44", "Pluripotent": "#E58FC0"}
SET_STYLE = {"six_gene_random_networks": ("six-gene random", "#4477AA"), "cycle_networks": ("cycle", "#228833"),
             "cycle_chain_autoreg_networks": ("cycle + chain + autoregulation", "#D77FB4")}
LINES_STEP, LINES_HEIGHT = 19.0, 105.0                                         # width per method and height of the panel in pt
LINES_LEFT, LINES_BOTTOM, LINES_TOP = 46, 72, 6                                # margins in pt
LINES_LEGEND = {"Real": 92, "Synthetic": 128}                                  # width of the legend in pt


# %% Functions
def bars(d, path, column, chance, ylabel, order, names, margins):
    """Bar per method with its networks as dots."""
    left, bottom = margins
    width, height = left + 4 + BAR * len(order), PANEL_HEIGHT + 5 + bottom
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([left / width, bottom / height, (width - left - 4) / width, PANEL_HEIGHT / height])
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = d[d.method == m][column].to_numpy()
        ax.bar(i, v.mean(), width=0.7, color=COLOR.get(m, "#B8B8B8"), edgecolor="black", linewidth=LINE, zorder=1)
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=2.5, color="black", alpha=0.45, linewidths=0, zorder=2)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="black", lw=0.8, capsize=2, capthick=0.8, zorder=3)
    ax.axhline(chance, color="black", lw=LINE, ls=(0, (4, 3)), zorder=0.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(0, 1.05 if column == "topk_f1" else None)
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, ax, path)


def radar(d, path, column, order, names, network_set):
    """Radar plot with one outline per method, in the layout of the radar plots of the main benchmark.

    Each axis is a real network or a synthetic network type (mean over its networks). The dashed line is a random ranking:
    1 for AUPRC x base rate, the base rate of the network for top-k F1. The plotted values are saved as csv.
    """
    if network_set == "Synthetic":
        d = d.assign(axis=d.network.str.replace(r"_network\d+$", "", regex=True))           # network type
        axes = synthetic_radar.axis_labels(d.rename(columns={"axis": "network_type"}))[0]
        labels, margin, pad = [str(k + 1) for k in range(len(axes))], 0.14, 2
    else:
        d, axes = d.assign(axis=d.network), real_radar.NETWORKS
        labels, margin, pad = [n.replace("B_cell_activation", "B cell\nactivation") for n in axes], 0.20, 4
    wide = d.pivot_table(index="axis", columns="method", values=column, aggfunc="mean").loc[axes, order]
    assert wide.notna().all().all(), f"{path.name}: a method has no score on some networks"
    base_rate = d[d.method == "TwINFER"].groupby("axis").base_rate.mean().loc[axes].to_numpy()
    random = base_rate if column == "topk_f1" else np.ones(len(axes))
    values = wide.assign(random_ranking=random).rename_axis(index="network_type" if network_set == "Synthetic" else "network", columns=None)
    values.insert(0, "axis", range(1, len(axes) + 1))
    values.to_csv(DATA / f"{path.stem}.csv")
    angle = np.linspace(0, 2 * np.pi, len(axes), endpoint=False)
    closed = np.r_[angle, angle[0]]
    fig = plt.figure(figsize=(RADAR_WIDTH / 72, RADAR_SIZE / 72))
    side = 1 - 2 * margin
    ax = fig.add_axes([margin * RADAR_SIZE / RADAR_WIDTH, margin, side * RADAR_SIZE / RADAR_WIDTH, side], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    handles = []
    for m, name in zip(order, names):
        v = wide[m].to_numpy()
        handles += ax.plot(closed, np.r_[v, v[0]], color=RADAR_COLOR[m], lw=LINE, zorder=5 if m == "TwINFER" else 3, label=name)
        if m == "TwINFER" and network_set == "Synthetic":
            ax.fill(closed, np.r_[v, v[0]], color=RADAR_COLOR[m], alpha=0.12, linewidth=0)
    if column == "topk_f1":
        chance = closed, np.r_[random, random[0]]
    else:
        chance = np.linspace(0, 2 * np.pi, 200), np.ones(200)                  # the same value on every axis: a circle
    handles += ax.plot(*chance, color="black", ls=(0, (4, 2)), lw=LINE, zorder=6, label="random ranking")
    ax.set_xticks(angle)
    ax.set_xticklabels(labels, fontsize=RADAR_FONT)
    ax.tick_params(axis="x", pad=pad, length=3.5)                              # same label distance as in the main radar plots
    ax.tick_params(axis="y", labelsize=RADAR_FONT)
    top = 1.05 * wide.to_numpy().max()
    if column == "topk_f1":
        top = min(1.0, max(0.6, top))
        ax.set_rticks(np.arange(0.2, top, 0.2))
    else:
        top = max(2.0, top)
        ax.set_rticks(np.arange(1, top) if top <= 6 else np.r_[1, np.arange(2, top, 2)])
    ax.set_ylim(0, top)
    ax.set_rlabel_position(360 - 180 / len(axes))                              # value labels between the last and the first axis
    ax.grid(color="#B0B0B0", linestyle="-", linewidth=LINE)
    ax.spines["polar"].set_linewidth(LINE)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((RADAR_SIZE - 4) / RADAR_WIDTH, 0.5), frameon=False,
               fontsize=RADAR_FONT, handlelength=2, borderaxespad=0)
    save(fig, ax, path)


def all_methods_table(additional):
    """Scores of the main and the additional methods on two time points, per network (mean over its simulations), and the set of each synthetic network."""
    tables = []
    for network_set in ("Synthetic", "Real"):
        runs = pd.read_csv(BENCHMARKS / f"{network_set.lower()}_network/plot_data/replicates_directed.csv").rename(columns={"auprc_x": "auprc_x_base_rate"})
        if network_set == "Synthetic":
            sets = runs.drop_duplicates("network").set_index("network")["set"]
        means = runs.groupby(["network", "method"], as_index=False)[["auprc_x_base_rate", "topk_f1", "base_rate"]].mean()
        tables.append(means.assign(network_set=network_set, method=means.method.replace(MAIN_NAME)))
    main = pd.concat(tables)
    additional = additional.assign(method=additional.method.replace(NAME))
    return pd.concat([main, additional[~additional.method.isin(main.method)]]), sets


def lines(d, path, column, order, names, network_set, sets):
    """One line per network across the methods, with the median and interquartile range over the networks.

    Synthetic networks are coloured by network set and shifted sideways, each by the same amount at every method, so that the dots overlap less.
    The dashed line is a random ranking: 1 for AUPRC x base rate, the median base rate of the networks for top-k F1.
    """
    real = network_set == "Real"
    wide = d.pivot(index="network", columns="method", values=column)[order]
    assert wide.notna().all().all(), f"{path.name}: a method has no score on some networks"
    x, values = np.arange(len(order)), wide.to_numpy()
    low, median, high = np.percentile(values, [25, 50, 75], axis=0)
    wide.to_csv(DATA / f"{path.stem}.csv")
    pd.DataFrame({"median": median, "percentile_25": low, "percentile_75": high}, index=wide.columns).to_csv(DATA / f"{path.stem}_summary.csv")

    if real:
        color, shift, drawing_order = NETWORK_COLOR, dict.fromkeys(wide.index, 0.0), list(NETWORK_COLOR)
        entries = [(n.replace("B_cell_activation", "B cell activation"), c) for n, c in NETWORK_COLOR.items()]
        line, dot = dict(lw=0.8, alpha=0.6), dict(s=12, alpha=1, linewidths=0.4, zorder=5)
    else:
        color = {n: SET_STYLE[sets[n]][1] for n in wide.index}
        shift = dict(zip(wide.index, np.random.default_rng(1).uniform(-0.16, 0.16, len(wide))))
        drawing_order = list(np.random.default_rng(0).permutation(wide.index))              # random, so that no set covers another
        entries = [(f"{label} (n = {(sets[wide.index] == s).sum()})", c) for s, (label, c) in SET_STYLE.items()]
        line, dot = dict(lw=0.35, alpha=0.28), dict(s=4, alpha=0.75, linewidths=0.2, zorder=3)

    legend_width = LINES_LEGEND[network_set]
    width, height = LINES_LEFT + 4 + LINES_STEP * (len(order) + 0.2) + legend_width, LINES_BOTTOM + LINES_HEIGHT + LINES_TOP
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([LINES_LEFT / width, LINES_BOTTOM / height, (width - LINES_LEFT - 4 - legend_width) / width, LINES_HEIGHT / height])
    for n in drawing_order:
        ax.plot(x + shift[n], wide.loc[n], color=color[n], solid_joinstyle="round", zorder=2, **line)
        ax.scatter(x + shift[n], wide.loc[n], color=color[n], edgecolors="white", **dot)
    handles = [plt.Line2D([], [], color=c, lw=0.8, marker="o", ms=3.4, mec="white", mew=0.4, label=label) for label, c in entries]
    handles += [plt.Line2D([], [], color="black", lw=1.2, solid_capstyle="round", label="median and IQR"),
                plt.Line2D([], [], color="#8C8C8C", lw=LINE, ls=(0, (4, 3)), label="random ranking")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6, handlelength=1.8, labelspacing=0.55,
              handletextpad=0.6, borderaxespad=0)
    for i in x:
        ax.plot([i - 0.3, i + 0.3], [median[i], median[i]], color="black", lw=1.2, solid_capstyle="round", zorder=6)
        ax.errorbar(i, median[i], yerr=[[median[i] - low[i]], [high[i] - median[i]]], color="black", lw=0.6, capsize=1.8, capthick=0.6, zorder=6)
    random = d[d.method == "TwINFER"].base_rate.median() if column == "topk_f1" else 1
    ax.axhline(random, color="#8C8C8C", lw=LINE, ls=(0, (4, 3)), zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(0, 1.05 if column == "topk_f1" else 1.05 * values.max())
    ax.set_ylabel("directed\ntop-k F1" if column == "topk_f1" else "directed AUPRC\n× base rate")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, ax, path)


def save(fig, ax, path):
    """Save the figure as PDF and close it."""
    ax.set_facecolor("none")
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def scatter(d, path):
    """GRNVBEM against co-expression, one point per network."""
    ran, failed = d[d.replicates_ran > 0], d[d.replicates_ran == 0]
    high = 1.08 * d[["coexpression_auprc_x_base_rate", "grnvbem_auprc_x_base_rate"]].max().max()
    low = 2 * STRIP
    assert ran.grnvbem_auprc_x_base_rate.min() > low
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    ax.plot([low, high], [low, high], color="grey", lw=LINE, ls=(0, (4, 3)), zorder=0)
    ax.axhline(low, color="grey", lw=LINE, ls=(0, (1, 2)), zorder=0)
    ax.scatter(ran.coexpression_auprc_x_base_rate, ran.grnvbem_auprc_x_base_rate, s=5, color="#0274b3", linewidths=0, zorder=3)
    b = ax.scatter(failed.coexpression_auprc_x_base_rate, [STRIP] * len(failed), s=5, facecolors="none", edgecolors="grey", linewidths=LINE, zorder=3)
    ax.set_xlim(0, high)
    ax.set_ylim(0, high)
    ticks = np.arange(1, high, 1 if high < 6 else 2)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("AUPRC × base rate,\nco-expression")
    ax.set_ylabel("AUPRC × base rate,\nGRNVBEM")
    ax.text(0.05, 0.95, f"$n$ = {len(ran)}", transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#0274b3")
    legend = ax.legend([b], [f"GRNVBEM failed ($n$ = {len(failed)})"], loc="upper left", frameon=False, borderpad=0, borderaxespad=0, handlelength=1, handletextpad=0.4)
    fs.save_fixed_width(fig, ax, str(path), SCATTER_WIDTH, 6, below=legend)


def scatter_f1(d, path):
    """GRNVBEM against co-expression, top-k F1, one point per network; the failed networks lie below the dotted line."""
    ran, failed = d[d.replicates_ran > 0], d[d.replicates_ran == 0]
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    ax.plot([0, 1], [0, 1], color="grey", lw=LINE, ls=(0, (4, 3)), zorder=0)
    ax.axhline(-0.05, color="grey", lw=LINE, ls=(0, (1, 2)), zorder=0)
    ax.scatter(ran.coexpression_topk_f1, ran.grnvbem_topk_f1, s=5, color="#0274b3", linewidths=0, zorder=3)
    b = ax.scatter(failed.coexpression_topk_f1, [-0.11] * len(failed), s=5, facecolors="none", edgecolors="grey", linewidths=LINE, zorder=3)
    ax.set_xlim(-0.17, 1.05)
    ax.set_ylim(-0.17, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("top-k F1,\nco-expression")
    ax.set_ylabel("top-k F1,\nGRNVBEM")
    ax.text(0.05, 0.95, f"$n$ = {len(ran)}", transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#0274b3")
    legend = ax.legend([b], [f"failed ($n$ = {len(failed)})"], loc="upper left", frameon=False, borderpad=0, borderaxespad=0, handlelength=1, handletextpad=0.4)
    fs.save_fixed_width(fig, ax, str(path), SCATTER_WIDTH, 6, below=legend)


# %% Main
if __name__ == "__main__":
    fs.illustrator_style({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "axes.linewidth": LINE, "xtick.major.width": LINE, "ytick.major.width": LINE,
                          "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2})
    for folder in ("radar_plots", "line_plots"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    all_methods, sets = all_methods_table(pd.read_csv(DATA / "additional_methods_two_time_points.csv"))
    for data_set, (ending, order, margins) in DATA_SETS.items():
        methods = pd.read_csv(DATA / f"additional_methods_{data_set}.csv")
        names = ["TwINFER (1 h, 20 h)" if m == "TwINFER" and ending else NAME.get(m, m) for m in order]
        for network_set in ("Synthetic", "Real"):
            m, name = methods[methods.network_set == network_set], ending + "_" + network_set.lower()
            chance = m[m.method == "TwINFER"].base_rate.mean()
            bars(m, OUT / f"additional_methods{name}.pdf", "auprc_x_base_rate", 1, "directed AUPRC\n× base rate", order, names, margins)
            bars(m, OUT / f"additional_methods{name}_topk_f1.pdf", "topk_f1", chance, "directed\ntop-k F1", order, names, margins)
            radar(m, OUT / "radar_plots" / f"additional_methods{name}_radar.pdf", "auprc_x_base_rate", order, names, network_set)
            radar(m, OUT / "radar_plots" / f"additional_methods{name}_topk_f1_radar.pdf", "topk_f1", order, names, network_set)
            if data_set == "two_time_points":                                  # the line plots of two time points also have the main methods
                m, order_lines, names_lines, stem = all_methods[all_methods.network_set == network_set], ALL_METHODS, ALL_METHODS, f"all_methods{name}"
            else:
                order_lines, names_lines, stem = order, names, f"additional_methods{name}"
            lines(m, OUT / "line_plots" / f"{stem}_lines.pdf", "auprc_x_base_rate", order_lines, names_lines, network_set, sets)
            lines(m, OUT / "line_plots" / f"{stem}_topk_f1_lines.pdf", "topk_f1", order_lines, names_lines, network_set, sets)
    grnvbem = pd.read_csv(DATA / "grnvbem_two_time_points.csv")
    for network_set in ("Synthetic", "Real"):
        g = grnvbem[grnvbem.network_set == network_set]
        scatter(g, OUT / f"grnvbem_vs_coexpression_{network_set.lower()}.pdf")
        scatter_f1(g, OUT / f"grnvbem_vs_coexpression_{network_set.lower()}_topk_f1.pdf")
