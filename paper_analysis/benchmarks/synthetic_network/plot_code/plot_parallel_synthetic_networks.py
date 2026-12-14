"""Parallel-coordinates plots of TwINFER and the BEELINE methods on the synthetic networks: AUPRC x base rate and top-k F1, for two schemes.

Network types on the x-axis (mean over the 3 random networks of a type x 10 simulation replicates, 6000 clones): the 5 types of six_gene_random_networks, a gap, then the 16 types of
cycle_chain_autoreg_networks. One line per method.
  cross_time DIRECTED: TwINFER = |rho_cross| alone (cross-time correlation of X at 1 h with Y at 20 h) vs BEELINE on the same clone split.
  t20_all   UNDIRECTED pairs: TwINFER |z_rho_Delta| of the twin pairs at 20 h vs BEELINE on the same 12,000 cells.
  directed  every ordered pair (X -> Y) scored against the directed connectivity matrix:
  TwINFER (thick)   |rho_cross| - |rho_s|: the absolute cross-time correlation of X at 1 h with Y at 20 h (3000 cross clones) minus the absolute shared twin correlation rho_s of X and Y
                    (1500 twin pairs at 20 h); the score can be negative and is ranked as it is.
    BEELINE           the seven methods on the 12,000 cells of the same clone split (two-time-point input); a method that gives both directions of a pair the same weight ties them.
AUPRC x base rate: 1.0 (black dashed line) = a random ranking.   top-k F1: k = number of true edges (directed edges for the directed scheme).
Axis names (vertical): "6 genes, <e> edges, All positive | All negative | 50% positive" and "<n> genes, <e> edges, Cycle <c>, Autoregulation or No autoregulation". No title.

PDFs: <output>/parallel/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed (inferred_networks: directed or cross_time). Default output: <project>/final_plots/benchmarks/<synthetic_network|real_network>.
Inputs  : <plot_data>/summary_by_type.csv (t20_all), summary_directed_by_type.csv (directed)   (analysis_code/compute_metrics.py)
Outputs : <plot_data>/synthetic_parallel_<scheme>_<metric>.csv (the plotted values), <output>/synthetic_parallel_<scheme>_<metric>.pdf (default <project>/final_plots/benchmarks/synthetic_network),
          scheme = t20_all or directed, metric = auprc_x or topk_f1
Usage   : source env.sh; python plot_parallel_synthetic_networks.py [--schemes t20_all directed] [--plot_data DIR] [--output DIR]
Requires: numpy, pandas, matplotlib
"""
# %% Imports
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
from twinfer.utils.paths import get_data_root
from paper_analysis.benchmarks.plot_code.benchmark_plots import cross_only

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 13, "ytick.labelsize": 14, "legend.fontsize": 14,
                     "axes.spines.top": False, "axes.spines.right": False})

BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
METHODS = {"t20_all": ["TwINFER"] + BEELINE, "cross_time": ["TwINFER"] + BEELINE, "directed": ["TwINFER"] + BEELINE}  # it has its own plots (design cross_time)
# PEARSON -> SPEARMAN in the colour table below (same colour)
COLOR = {"TwINFER": "#2a78d6", "TwINFER |rho_cross|": "#8fbbec", "GENIE3": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100",
         "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}
TWINFER_LABEL = {"t20_all": r"TwINFER $|z_{\rho_{\Delta}}|$", "cross_time": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "directed": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}| - |\rho_{s}|$"}
LABEL = {"SPEARMAN": "co-expression", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "GRNBOOST2": "GRNBoost2"}  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
SWEEP = {"grn_n6_e5_pos100_density": "6 genes, 5 edges\nAll positive", "grn_n6_e9_pos100_center": "6 genes, 9 edges\nAll positive",
         "grn_n6_e13_pos100_density": "6 genes, 13 edges\nAll positive", "grn_n6_e9_pos0_sign_ratio": "6 genes, 9 edges\nAll negative",
         "grn_n6_e9_pos50_sign_ratio": "6 genes, 9 edges\n50% positive"}
YLABEL = {"t20_all": {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}, "cross_time": {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}, "directed": {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}}


# %% Functions
def mixed_key(network_type):
    """Tuple (genes, edges, cycle, autoregulation) read from a mixed network name ``grn_n<g>_e<e>_c<c>_a<a>_pos50``."""
    return tuple(map(int, re.match(r"grn_n(\d+)_e(\d+)_c(\d+)_a(\d+)_pos50", network_type).groups()))


def axis_order(summary):
    """Order and labels of the network axes: the sweep networks first, then the mixed networks sorted by genes, edges, cycle and autoregulation; returns (sweep, mixed, label)."""
    sweep = [t for t in SWEEP if t in set(summary.network_type)]
    mixed = sorted((t for t in set(summary.network_type) if t not in SWEEP), key=mixed_key)
    label = dict(SWEEP)
    for t in mixed:
        n, e, c, a = mixed_key(t)
        label[t] = f"{n} genes, {e} edges\nCycle {c}\n" + ("Autoregulation" if a else "No autoregulation")
    return sweep, mixed, label


def parallel(summary, scheme, metric, plot_data, output):
    """Parallel-coordinates plot of one metric: one line per method across the networks; saves the values and the figure."""
    methods = METHODS[scheme]
    sweep, mixed, label = axis_order(summary)
    order = sweep + mixed
    wide = summary.pivot(index="network_type", columns="method", values=metric)[methods].loc[order]
    wide.index = [label[t].replace("\n", ", ") for t in order]        # one line per name, drawn vertically
    wide.to_csv(Path(plot_data) / f"synthetic_parallel_{scheme}_{metric}.csv")
    x = np.r_[np.arange(len(sweep)), np.arange(len(mixed)) + len(sweep) + 0.8]           # a gap between the two sets
    fig, ax = plt.subplots(figsize=(19, 11))
    for xi in x:
        ax.axvline(xi, color="#e6e6e6", lw=1, zorder=0)
    for m in methods:
        main = m == "TwINFER"
        ax.plot(x, wide[m].to_numpy(), color=COLOR[m], lw=3.4 if main else 1.6, marker="o", ms=9 if main else 5, markerfacecolor=COLOR[m], markeredgecolor=COLOR[m],
                zorder=5 if main else 3, label=TWINFER_LABEL[scheme] if main else LABEL.get(m, m))
    if metric == "auprc_x":
        ax.axhline(1, color="black", ls=(0, (5, 3)), lw=1.8, zorder=2)
    else:
        ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(wide.index, rotation=90, ha="center", va="top")
    ax.set_ylabel(YLABEL[scheme][metric])
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.005, 1.0))
    ax.set_facecolor("none")
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(output) / "parallel" / {"t20_all": "unsigned_undirected", "cross_time": "cross_time", "directed": "directed"}[scheme]
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"synthetic_parallel_{scheme}_{metric}.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def main():
    """Command line entry point of the script: parallel-coordinates plots of TwINFER and the BEELINE methods on the synthetic networks: AUPRC x base rate and top-k F1, for two schemes."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schemes", nargs="+", default=["t20_all", "cross_time", "directed"], choices=["t20_all", "cross_time", "directed"])
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for scheme in args.schemes:
        if scheme == "t20_all":
            summary = pd.read_csv(Path(args.plot_data) / "summary_by_type.csv")
            summary = summary[summary.scheme == "t20_all"]
        else:
            summary = pd.read_csv(Path(args.plot_data) / "summary_directed_by_type.csv")
            if scheme == "cross_time":
                summary = cross_only(summary)
        summary = summary[summary.set != "cycle_networks"]          # the pure cycles are in the radar plots only
        for metric in ("auprc_x", "topk_f1"):
            parallel(summary, scheme, metric, args.plot_data, args.output)


# %% Main
if __name__ == "__main__":
    main()
