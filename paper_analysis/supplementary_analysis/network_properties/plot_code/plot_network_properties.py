"""TwINFER and the other methods on synthetic networks that differ in one property: density, cycle length or autoregulation.

Every method ranks the ordered gene pairs of the two-time data (1 h and 20 h). The score is either
    auprc_x    area under the precision-recall curve / base rate. 1 = random ranking; the largest possible value is 1 / base rate.
    topk_f1    F1 of the k best pairs, k = number of true edges. Random pairs give the base rate.
Self-regulation is not scored.

Figures (one per property and score, and one legend)
    density           six-gene random networks with 5, 9 or 13 activating edges; 3 networks per group
    cycle_length      single activating cycles of 3 to 6 genes; 1 network per group
    autoregulation    networks with one cycle, without or with self-regulation of half of the genes; 24 networks per group
A point is the mean over the networks of a group, each simulated 10 times. Error bars are standard deviations across the networks, or across
the 10 simulations for the cycles. Dashed line: random ranking.

Input
    <benchmarks>/synthetic_network/plot_data/replicates_directed.csv    written by compute_metrics.py
Output
    final_plots/supplementary_analysis/network_properties/<property>_<score>.pdf and legend.pdf
    final_figure_data/supplementary_analysis/network_properties/plot_data/<property>_<score>.csv    the plotted values
Example
    source env.sh
    python3 plot_network_properties.py
"""
# %% Imports
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from paper_analysis.benchmarks.real_network.plot_code import plot_radar_real_networks as radar
from paper_analysis.plot_helpers import figure_style as fs
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
SCORES = ROOT / "final_figure_data/benchmarks/synthetic_network/plot_data/replicates_directed.csv"
PLOT_DATA = ROOT / "final_figure_data/supplementary_analysis/network_properties/plot_data"
OUTPUT = ROOT / "final_plots/supplementary_analysis/network_properties"
PAGE = (230, 150)                                                                # width and height in pt
LINE = 0.5                                                                       # width of every line in pt
YLABEL = {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}


def cycle_networks(autoregulation):
    """Network types with one cycle: 6 or 10 genes, two densities and two cycle lengths."""
    types = []
    for genes, self_loops, edge_counts, cycles in ((6, 3, (6, 12), (3, 4)), (10, 5, (10, 20), (5, 8))):
        for edges, cycle in itertools.product(edge_counts, cycles):
            types.append(f"grn_n{genes}_e{edges}_c{cycle}_a{self_loops if autoregulation else 0}_pos50")
    return types


# For each property: the groups (label: network types), the x-axis label and the position of the first group.
PROPERTIES = {
    "density": ({"5 edges": ["grn_n6_e5_pos100_density"], "9 edges": ["grn_n6_e9_pos100_center"], "13 edges": ["grn_n6_e13_pos100_density"]},
                "six-gene random networks, all positive", 5),
    "cycle_length": ({str(n): [f"cycle_g{n}"] for n in (3, 4, 5, 6)}, "number of genes in cycle", 3),
    "autoregulation": ({"No autoregulation": cycle_networks(False), "Autoregulation": cycle_networks(True)},
                       "cycle and chain networks, 6 and 10 genes", 5),
}


# %% Functions
def group_table(scores, groups, score):
    """Mean and standard deviation of a score per method and group, with the score of a random and of a perfect ranking."""
    rows = []
    for label, types in groups.items():
        runs = scores[scores.network_type.isin(types)]
        base_rate = runs.groupby("network").base_rate.first()
        for method, table in runs.groupby("method"):
            networks = table.groupby("network")[score].mean()
            # A single network has no spread between networks: use the spread between its simulations.
            sd = networks.std() if len(networks) > 1 else table[score].std()
            rows.append(dict(group=label, method=method, mean=networks.mean(), sd=sd, n_networks=len(networks), n_runs=len(table),
                             random=1.0 if score == "auprc_x" else base_rate.mean(), max_possible=(1 / base_rate).mean() if score == "auprc_x" else 1.0))
    return pd.DataFrame(rows)


def save(fig, path):
    """Save a figure as a transparent PDF and close it."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def draw(table, groups, xlabel, first, score, methods, path):
    """One line per method through the groups."""
    fig, ax = plt.subplots(figsize=(PAGE[0] / 72, PAGE[1] / 72))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.25)
    ax.set_facecolor("none")
    x = np.arange(len(groups), dtype=float) * 4 + first
    # The methods are shifted a little so that their points do not hide each other.
    for method, shift in zip(methods, np.linspace(-0.55, 0.55, len(methods))):
        values = table[table.method == method].set_index("group").loc[list(groups)]
        twinfer = method == "TwINFER"
        ax.errorbar(x + shift, values["mean"], yerr=values.sd, color=radar.COLOR[method], lw=LINE, marker="o", ms=3.2 if twinfer else 2.0, elinewidth=LINE,
                    capsize=1.6 if twinfer else 1.2, capthick=LINE, zorder=5 if twinfer else 3)
    dashed = dict(color="black", ls=(0, (4, 2)), lw=LINE, zorder=1)
    if score == "auprc_x":
        ax.axhline(1, **dashed)
        low, high = ax.get_ylim()
        ax.set_ylim(min(low, 1 - 0.06 * (high - 1)), high)
    else:
        for position, value in zip(x, table.drop_duplicates("group").set_index("group").loc[list(groups)].random):
            ax.plot([position - 1, position + 1], [value, value], **dashed)
        ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(x[0] - 1.8, x[-1] + 1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(YLABEL[score])
    save(fig, path)


def draw_legend(methods, path):
    """The legend of all figures as its own PDF."""
    fig = plt.figure(figsize=(1.4, 0.15 * len(methods) + 0.1))
    handles = [Line2D([], [], color=radar.COLOR[m], lw=LINE, marker="o", ms=3 if m == "TwINFER" else 2, label=radar.LABEL.get(m, m)) for m in methods]
    fig.legend(handles=handles, loc="center", frameon=False)
    save(fig, path)


# %% Main
if __name__ == "__main__":
    fs.illustrator_style({"axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False,
                          "axes.linewidth": LINE, "xtick.major.width": LINE, "ytick.major.width": LINE, "xtick.major.size": 2, "ytick.major.size": 2})
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Colours and order of the methods as in the radar plots: TwINFER, then the best method first.
    radar.load_mean_metrics_style()
    methods = ["TwINFER"] + radar.GRADE[::-1]
    scores = pd.read_csv(SCORES)
    scores = scores[scores.method.isin(methods)]
    for (name, (groups, xlabel, first)), score in itertools.product(PROPERTIES.items(), YLABEL):
        table = group_table(scores, groups, score)
        table.to_csv(PLOT_DATA / f"{name}_{score}.csv", index=False)
        draw(table, groups, xlabel, first, score, methods, OUTPUT / f"{name}_{score}.pdf")
    draw_legend(methods, OUTPUT / "legend.pdf")
