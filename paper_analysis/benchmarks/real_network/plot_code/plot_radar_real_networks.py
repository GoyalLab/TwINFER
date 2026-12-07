"""Radar plots of TwINFER and the BEELINE methods on the seven real-network simulations: AUPRC x base rate and top-k F1.

One radar per design and metric; each axis is a network (mean over the 10 simulation replicates, 12,000 clones, every method on the same simulated data; B cell divided at 200 h, EMT at 600 h, all others at 200 h):
  same_time   one time point (20 h), UNDIRECTED pairs: TwINFER |z_rho_Delta| of the twin pairs vs BEELINE on the same cells
  directed    two time points (1 h and 20 h), DIRECTED pairs on the 12,000-clone split 3,000 | 3,000 | 6,000 (see analysis_code/run_twinfer.py): TwINFER |rho_cross| - |rho_s| (absolute values subtracted) vs BEELINE on the same cells
  cross_time  the same directed pairs, TwINFER = |rho_cross| alone (--directed_only); a symmetric BEELINE method ties the two directions of a pair
SIGNED radars (--signed): the project's signed AUPRC / top-k F1 (paper_analysis/benchmarks/analysis_code/signed_scoring.py), files radar_signed_<design>_<metric>; the sign of a TwINFER score is the sign of z_rho_Delta (same_time) or of rho_cross
(directed, cross_time); BEELINE: sign of the weight; all methods are drawn (GENIE3, GRNBoost2, PIDC, SCODE take the sign of the Spearman correlation of the pair).
AUPRC x base rate: 1.0 (black dashed circle) = a random ranking.   top-k F1: k = number of true edges, 1.0 = perfect. Axis names: the network names. No title (the file name says design and metric).

PDFs: <output>/radar/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed. Default output: <project>/final_plots/benchmarks/real_network.
Inputs  : <plot_data>/summary_by_network.csv, summary_directed_by_network.csv, summary_signed_by_network.csv   (analysis_code/compute_metrics.py, compute_metrics_signed.py)
Outputs : <plot_data>/real_radar_<design>_<metric>.csv (the plotted values), <output>/radar/<scoring>/real_radar_<design>_<metric>.pdf, metric = auprc_x or topk_f1
Usage   : source env.sh; python plot_radar_real_networks.py [--plot_data DIR] [--output DIR] [--directed_only | --signed]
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
                     "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "legend.fontsize": 12})

NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
NAME = {"B_cell_activation": "B cell activation"}
# METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]      [2026-11-12: SPEARMAN replaces PEARSON]
METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
# [2026-11-12: PEARSON -> SPEARMAN in the colour table below (same colour)]
# COLOR = {"TwINFER": "#2a78d6", "TwINFER |rho_cross|": "#8fbbec", "GENIE3": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100",
#          "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}      [2026-11-16 replaced: colours and legend of the mean-metrics radar, see load_mean_metrics_style()]
COLOR = {}
GRADE = []                                             # competitors, weakest first (set by load_mean_metrics_style)
RANDOM_COLOR, RANDOM_LS = "#8C8C8C", (0, (4, 2))       # random predictor: grey dashed, as in the mean-metrics radar
# LABEL = {"GRNBOOST2": "GRNBoost2", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot


MEAN_METRICS_PLOT_DATA = {}      # [2026-12-03] set name -> plot_data folder overriding <final_figure_data>/benchmarks/<set>/plot_data in load_mean_metrics_style (12k-clone synthetic set)


def load_mean_metrics_style():
    """[2026-11-16] Colours of ../../plot_code/plot_radar_metric_means.py: TwINFER orange, competitors on its blue -> green gradient in the same order
    (mean over all 8 axes of both sets, one_and_two_time variant, weakest first), so the per-network radars and their legends match the mean-metrics radar."""
    import importlib.util
    # spec = importlib.util.spec_from_file_location("plot_radar_metric_means", Path(__file__).resolve().parents[2] / "plot_radar_metric_means.py")      [2026-12-06 replaced: moved into plot_code / analysis_code]
    spec = importlib.util.spec_from_file_location("plot_radar_metric_means", Path(__file__).resolve().parents[2] / "plot_code" / "plot_radar_metric_means.py")
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    pooled = 0
    for name, (_, net_col, sources) in mm.SETS.items():
        # t, _ = mm.means(ROOT / "final_figure_data" / "benchmarks" / name / "plot_data", net_col, sources)      [2026-12-03 replaced: MEAN_METRICS_PLOT_DATA]
        t, _ = mm.means(MEAN_METRICS_PLOT_DATA.get(name, ROOT / "final_figure_data" / "benchmarks" / name / "plot_data"), net_col, sources)
        pooled = pooled + pd.concat([t["auprc"], t["topk_f1"]], axis=1).mean(axis=1)
    mm.set_colors(list(pooled.drop(["TwINFER", "Random"]).sort_values().index))
    COLOR.update(mm.COLOR)
    GRADE[:] = mm.GRADE
    print("gradient order (weakest -> strongest):", GRADE)
METHODS_DIRECTED = METHODS
DESIGNS = {"same_time": r"TwINFER $|z_{\rho_{\Delta}}|$",
           "cross_time": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$",
           "directed": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}| - |\rho_{s}|$"}     # design: legend name of TwINFER
PREFIX = "radar"                                       # "radar_signed" with --signed
METRICS = {"auprc_x": 1.0, "topk_f1": None}          # metric: value of the dashed chance circle (none for top-k F1)


def axis_names():
    return {net: NAME.get(net, net) for net in NETWORKS}


def cross_only(summary):
    """The plain-cross-correlation design of a directed summary: TwINFER = |rho_cross| alone (the subtraction line is dropped)."""
    s = summary[summary.method != "TwINFER"].copy()
    s["method"] = s.method.replace({"TwINFER |rho_cross|": "TwINFER"})
    return s


PAGE = 230.0 / 72.0                                    # 230 pt wide (and high); every font size below is in real points
FONT = 6                                               # numbers on the axes, value numbers and legend: one size


def folder_of(output, design):
    folder = Path(output) / "radar" / ("signed" if PREFIX == "radar_signed" else {"same_time": "unsigned_undirected", "cross_time": "cross_time", "directed": "directed"}[design])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def legend_figure(design, methods, output):
    """The method legend of the radars of one design as its own small PDF (the radar itself is 230 pt wide and has no legend)."""
    from matplotlib.lines import Line2D
    # handles = [Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.8, label=DESIGNS[design] if m == "TwINFER" else LABEL.get(m, m)) for m in methods]
    # fig = plt.figure(figsize=(2.4, 0.18 * len(methods) + 0.2))      [2026-11-16 replaced: the legend of the mean-metrics radar (TwINFER, then the competitors strongest first, then the random predictor)]
    order = ["TwINFER"] + [m for m in GRADE[::-1] if m in methods]
    handles = [Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.9, label=LABEL.get(m, m)) for m in order]
    handles.append(Line2D([], [], color=RANDOM_COLOR, lw=0.9, ls=RANDOM_LS, label="Random predictor"))
    fig = plt.figure(figsize=(1.6, 0.18 * len(order) + 0.2))
    fig.legend(handles=handles, loc="center", frameon=False, fontsize=FONT, handlelength=2.0)
    fig.savefig(folder_of(output, design) / f"real_{PREFIX}_{design}_legend.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def radar(summary, design, metric, names, plot_data, output):
    twinfer_label, chance = DESIGNS[design], METRICS[metric]
    methods = METHODS_DIRECTED if design == "directed" else METHODS
    wide = summary[summary.design == design].pivot(index="network", columns="method", values=metric)[methods].loc[NETWORKS]
    wide.index = [names[n] for n in NETWORKS]
    wide.to_csv(Path(plot_data) / f"real_{PREFIX}_{design}_{metric}.csv")
    angle = np.linspace(0, 2 * np.pi, len(wide), endpoint=False)
    closed = np.r_[angle, angle[:1]]
    fig = plt.figure(figsize=(PAGE, PAGE))                             # exactly 230 x 230 pt (no tight cropping)
    ax = fig.add_axes([0.20, 0.20, 0.60, 0.60], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for m in methods:
        v = np.r_[wide[m].to_numpy(), wide[m].to_numpy()[:1]]
        twinfer_line = m == "TwINFER"
        # ax.plot(closed, v, color=COLOR[m], lw=1.4 if twinfer_line else 0.7, zorder=5 if twinfer_line else 3)
        # if twinfer_line:
        #     ax.fill(closed, v, color=COLOR[m], alpha=0.12)      [2026-11-16 replaced: line widths of the mean-metrics radar, no shading]
        ax.plot(closed, v, color=COLOR[m], lw=1.6 if twinfer_line else 0.9, zorder=5 if twinfer_line else 3)
    if chance:
        # ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, chance), color="black", ls=(0, (4, 2)), lw=0.8, zorder=6)      # random ranking      [2026-11-16 replaced: grey dashed, as the mean-metrics random predictor]
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, chance), color=RANDOM_COLOR, ls=RANDOM_LS, lw=0.9, zorder=4)      # random ranking
    ax.set_xticks(angle)
    ax.set_xticklabels([n.replace("B cell activation", "B cell\nactivation") for n in wide.index], fontsize=FONT)   # the names of the networks (7 axes: they fit at 230 pt)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", labelsize=FONT)
    ax.grid(linewidth=0.4)
    ax.spines["polar"].set_linewidth(0.5)
    top = np.nanmax(wide[methods].to_numpy()) * 1.05
    ymax = max(2.0, top) if metric == "auprc_x" else min(1.0, max(0.6, top))
    ax.set_ylim(0, ymax)
    # [2026-11-09 changed: with a long axis the numbers crowd; chance (1) is always labelled, the other labels are 2 apart beyond 6]
    if metric == "auprc_x":
        ax.set_rticks(list(np.arange(1, ymax, 1.0)) if ymax <= 6 else [1.0] + list(np.arange(2, ymax, 2.0)))
    else:
        ax.set_rticks(np.arange(0.2, ymax, 0.2))
    ax.set_rlabel_position(360 - 180 / len(angle))                     # value labels in the gap between the last and the first axis
    ax.set_facecolor("none")
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(folder_of(output, design) / f"real_{PREFIX}_{design}_{metric}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    parser.add_argument("--signed", action="store_true", help="signed scoring (summary_signed_by_network.csv): designs same_time (undirected, sign of z_rho_Delta) and directed (sign of rho_cross); files radar_signed_*")
    parser.add_argument("--directed_only", action="store_true", help="only the directed radars (summary_directed_by_network.csv)")
    args = parser.parse_args()
    Path(args.plot_data).mkdir(parents=True, exist_ok=True)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    if args.signed:
        global PREFIX, METHODS, METHODS_DIRECTED
        PREFIX = "radar_signed"
        # METHODS = ["TwINFER", "PEARSON", "PPCOR", "SCSGL"]                  # only the methods whose output has a sign (PIDC, GENIE3, GRNBoost2 and SCODE give positive weights only)      [2026-11-12: SPEARMAN replaces PEARSON]
        METHODS = ["TwINFER", "SPEARMAN", "PPCOR", "SCSGL"]                  # only the methods whose output has a sign (PIDC, GENIE3, GRNBoost2 and SCODE give positive weights only)
        METHODS_DIRECTED = METHODS
        DESIGNS["same_time"] = r"TwINFER $z_{\rho_{\Delta}}$ (signed)"
        DESIGNS["cross_time"] = r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ (signed)"
        DESIGNS["directed"] = r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ - $|\rho_{s}|$ (signed)"
        summary = pd.read_csv(Path(args.plot_data) / "summary_signed_by_network.csv")
        designs = ["same_time", "cross_time", "directed"]
    elif args.directed_only:                                             # directed scoring: summary_directed_by_network.csv (design cross_12000)
        directed = pd.read_csv(Path(args.plot_data) / "summary_directed_by_network.csv")
        summary = pd.concat([directed.assign(design="directed"), cross_only(directed).assign(design="cross_time")])
        designs = ["directed", "cross_time"]
    else:
        summary = pd.read_csv(Path(args.plot_data) / "summary_by_network.csv")
        designs = ["same_time"]
    load_mean_metrics_style()      # [2026-11-16]
    names = axis_names()
    for design in designs:
        for metric in METRICS:
            methods = radar(summary, design, metric, names, args.plot_data, args.output)
        legend_figure(design, methods, args.output)


if __name__ == "__main__":
    main()
