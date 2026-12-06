"""Parallel-coordinates plots of TwINFER and the BEELINE methods on the seven real-network simulations: AUPRC x base rate and top-k F1, for two designs.

TEMPORARY: these plots show the rule-model simulations as they are now (6,000 clones, 10 replicates per network; B cell divided at 200 h, EMT at 600 h, all others at 200 h).
The simulations may still change (unregulated-gene level, K convention), and the plots will then have to be remade from the new data.

Networks on the x-axis, one line per method (mean over the 10 simulation replicates).
  cross_time DIRECTED, 6,000 clones: TwINFER = |rho_cross| alone (cross-time correlation of X at 1 h with Y at 20 h) vs BEELINE on the same cells.
  same_time  UNDIRECTED pairs, 12,000 clones: TwINFER |z_rho_Delta| of the twin pairs at 20 h vs BEELINE on all 12,000 cells at 20 h.
  directed   every ordered pair (X -> Y) scored against the directed ground truth, 6,000 clones:
  TwINFER (thick)   |rho_cross| - |rho_s|: the absolute cross-time correlation of X at 1 h with Y at 20 h (3000 cross clones) minus the absolute shared twin correlation rho_s of X and Y
                    (1500 twin pairs at 20 h); the score can be negative and is ranked as it is.
    BEELINE           the seven methods on the 12,000 cells of the same clones (cross-time design); a method that gives both directions of a pair the same weight ties them.
AUPRC x base rate: 1.0 (black dashed line) = a random ranking.   top-k F1: k = number of true edges (directed edges for the directed design).
No title (the file name says design and metric).

PDFs: <output>/parallel/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed (inferred_networks: directed or cross_time). Default output: <project>/final_plots/benchmarks/<synthetic_network|real_network>.
Inputs  : <plot_data>/summary_by_network.csv (same_time), summary_directed_by_network.csv (directed)   (analysis_code/compute_metrics.py)
Outputs : <plot_data>/real_parallel_<design>_<metric>.csv (the plotted values), <output>/real_parallel_<design>_<metric>.pdf, design = same_time or directed, metric = auprc_x or topk_f1
Usage   : source env.sh; python plot_parallel_real_networks.py [--designs same_time directed] [--plot_data DIR] [--output DIR]
Requires: numpy, pandas, matplotlib
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
                     "axes.spines.top": False, "axes.spines.right": False})

NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
NAME = {"B_cell_activation": "B cell activation"}
# BEELINE = ["GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]      [2026-11-12: SPEARMAN replaces PEARSON]
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
METHODS = {"same_time": ["TwINFER"] + BEELINE, "cross_time": ["TwINFER"] + BEELINE, "directed": ["TwINFER"] + BEELINE}      # [2026-11-09 the |rho_cross| line is not drawn here any more: it has its own plots (design cross_time)]
# [2026-11-12: PEARSON -> SPEARMAN in the colour table below (same colour)]
COLOR = {"TwINFER": "#2a78d6", "TwINFER |rho_cross|": "#8fbbec", "GENIE3": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100",
         "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}
TWINFER_LABEL = {"same_time": r"TwINFER $|z_{\rho_{\Delta}}|$", "cross_time": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "directed": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}| - |\rho_{s}|$"}
# LABEL = {"TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "GRNBOOST2": "GRNBoost2"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "GRNBOOST2": "GRNBoost2"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
YLABEL = {"same_time": {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}, "cross_time": {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}, "directed": {"auprc_x": "AUPRC × base rate", "topk_f1": "top-k F1"}}


def cross_only(summary):
    """The plain-cross-correlation design of a directed summary: TwINFER = |rho_cross| alone (the subtraction line is dropped)."""
    s = summary[summary.method != "TwINFER"].copy()
    s["method"] = s.method.replace({"TwINFER |rho_cross|": "TwINFER"})
    return s


def parallel(summary, design, metric, plot_data, output):
    methods = METHODS[design]
    wide = summary.pivot(index="network", columns="method", values=metric)[methods].loc[NETWORKS]
    wide.index = [NAME.get(n, n) for n in NETWORKS]
    wide.to_csv(Path(plot_data) / f"real_parallel_{design}_{metric}.csv")
    fig, ax = plt.subplots(figsize=(13, 7))
    x = np.arange(len(NETWORKS))
    for xi in x:
        ax.axvline(xi, color="#e6e6e6", lw=1, zorder=0)
    for m in methods:
        main = m == "TwINFER"
        ax.plot(x, wide[m].to_numpy(), color=COLOR[m], lw=3.4 if main else 1.6, marker="o", ms=9 if main else 5, markerfacecolor=COLOR[m], markeredgecolor=COLOR[m], zorder=5 if main else 3, label=TWINFER_LABEL[design] if main else LABEL.get(m, m))
    if metric == "auprc_x":
        ax.axhline(1, color="black", ls=(0, (5, 3)), lw=1.8, zorder=2)
    else:
        ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(wide.index)
    ax.set_ylabel(YLABEL[design][metric])
    ax.set_xlim(-0.3, len(NETWORKS) - 0.7)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_facecolor("none")
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(output) / "parallel" / {"same_time": "unsigned_undirected", "cross_time": "cross_time", "directed": "directed"}[design]
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"real_parallel_{design}_{metric}.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--designs", nargs="+", default=["same_time", "cross_time", "directed"], choices=["same_time", "cross_time", "directed"])
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for design in args.designs:
        if design == "same_time":
            summary = pd.read_csv(Path(args.plot_data) / "summary_by_network.csv")
            summary = summary[summary.design == "same_time"]
        else:
            summary = pd.read_csv(Path(args.plot_data) / "summary_directed_by_network.csv")
            if design == "cross_time":
                summary = cross_only(summary)
        for metric in ("auprc_x", "topk_f1"):
            parallel(summary, design, metric, args.plot_data, args.output)


if __name__ == "__main__":
    main()
