"""Radar plots of TwINFER and the BEELINE methods on the synthetic networks: AUPRC x base rate and top-k F1.

One radar per scheme and metric (schemes t20_all, cross_time and directed) (t20_all = TwINFER |z_U| of one time point vs BEELINE on the same 12,000 cells at 20 h; t1_t20 = TwINFER |twin
cross-correlation cc| of two time points, 1 h and 20 h, vs BEELINE on the same 12,000 cells). Each axis is a network type (mean over its 3 random networks x 10 simulation replicates, 6000 clones, 20 h after the division; the pure cycles: 1 network x 10 replicates):
the 5 types of six_gene_random_networks first, then the 16 types of cycle_chain_autoreg_networks, then the 4 pure cycles (cycle_g3 ... cycle_g6) where BEELINE results exist. Undirected edges, every method on the same input.
  SIGNED radars (--signed): the project's signed AUPRC / top-k F1 (paper_analysis/benchmarks/analysis_code/signed_scoring.py), files radar_signed_<scheme>_<metric>; t20_all: undirected pairs, TwINFER ranks by |z_rho_Delta| and its sign is the sign of z_rho_Delta;
directed: ordered pairs, TwINFER ranks by |rho_cross| - |rho_s| and its sign is the sign of rho_cross; BEELINE: sign of the weight; all methods are drawn (GENIE3, GRNBoost2, PIDC, SCODE take the sign of the Spearman correlation of the pair).
DIRECTED radars (--directed_only): scheme cross_time = |rho_cross| alone, scheme directed = |rho_cross| - |rho_s|; every ordered pair (X -> Y) is scored against the directed matrix; TwINFER = |rho_cross| - |rho_s| (absolute values subtracted;
the directed radars show this new metric only, no |rho_cross| line); BEELINE on the same clone split, a symmetric method ties the two directions.
AUPRC x base rate: 1.0 (black dashed circle) = a random ranking.   top-k F1: k = number of true edges, 1.0 = perfect.
Axis names: six_gene_random_networks  "6 genes, <e> edges / All positive | All negative | 50% positive";
  cycle_chain_autoreg_networks  "<n> genes, <e> edges / Cycle <c> / Autoregulation or No autoregulation". No title (the file name says scheme and metric).

PDFs: <output>/radar/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed (inferred_networks: directed or cross_time). Default output: <project>/final_plots/benchmarks/<synthetic_network|real_network>.
Inputs  : <plot_data>/summary_by_type.csv, summary_directed_by_type.csv   (compute_metrics.py)
Outputs : <plot_data>/synthetic_radar_<scheme>_<metric>.csv (the plotted values), <output>/synthetic_radar_<scheme>_<metric>.pdf (default <project>/final_plots/benchmarks/synthetic_network),
          metric = auprc_x or topk_f1
Usage   : source env.sh; python plot_radar_synthetic_networks.py [--plot_data DIR] [--output DIR]
Requires: numpy, pandas, matplotlib
"""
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

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

# METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]      [2026-11-12: SPEARMAN replaces PEARSON]
METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
# [2026-11-12: PEARSON -> SPEARMAN in the colour table below (same colour)]
COLOR = {"TwINFER": "#2a78d6", "TwINFER |rho_cross|": "#8fbbec", "GENIE3": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100",
         "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}
# LABEL = {"GRNBOOST2": "GRNBoost2", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
# METHODS_DIRECTED = ["TwINFER", "TwINFER |rho_cross|"] + METHODS[1:]      [2026-11-09 removed: the directed radars show the new metric only]
METHODS_DIRECTED = METHODS
# SCHEMES = {"t20_all": r"TwINFER $|z_{\rho_{\Delta}}|$", "t1_t20": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$",      [2026-11-09 replaced: the cross-time design is directed by definition, see the directed radars]
SCHEMES = {"t20_all": r"TwINFER $|z_{\rho_{\Delta}}|$",
           "cross_time": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$",
           "directed": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}| - |\rho_{s}|$"}   # scheme: legend name of TwINFER
SWEEP = {"grn_n6_e5_pos100_density": "6 genes, 5 edges\nAll positive", "grn_n6_e9_pos100_center": "6 genes, 9 edges\nAll positive",
         "grn_n6_e13_pos100_density": "6 genes, 13 edges\nAll positive", "grn_n6_e9_pos0_sign_ratio": "6 genes, 9 edges\nAll negative",
         "grn_n6_e9_pos50_sign_ratio": "6 genes, 9 edges\n50% positive"}
PREFIX = "radar"                                       # "radar_signed" with --signed
METRICS = {"auprc_x": 1.0, "topk_f1": None}          # metric: value of the dashed chance circle (none for top-k F1)


def mixed_key(network_type):
    return tuple(map(int, re.match(r"grn_n(\d+)_e(\d+)_c(\d+)_a(\d+)_pos50", network_type).groups()))


def axis_labels(summary):
    types = set(summary.network_type)
    sweep = [t for t in SWEEP if t in types]
    cycles = sorted(t for t in types if t.startswith("cycle_g"))                       # the pure cycles cycle_g3 ... cycle_g6 (network set cycle_networks)
    mixed = sorted((t for t in types if t not in SWEEP and t not in cycles), key=mixed_key)
    label = dict(SWEEP)
    for t in mixed:
        n, e, c, a = mixed_key(t)
        label[t] = f"{n} genes, {e} edges\nCycle {c}\n" + ("Autoregulation" if a else "No autoregulation")
    for t in cycles:
        label[t] = f"{t[7:]}-gene cycle"
    return sweep + mixed + cycles, label


def cross_only(summary):
    """The plain-cross-correlation design of a directed summary: TwINFER = |rho_cross| alone (the subtraction line is dropped)."""
    s = summary[summary.method != "TwINFER"].copy()
    s["method"] = s.method.replace({"TwINFER |rho_cross|": "TwINFER"})
    return s


PAGE = 230.0 / 72.0                                    # 230 pt wide (and high); every font size below is in real points
FONT = 6                                               # numbers on the axes, value numbers and legend: one size


def folder_of(output, scheme):
    folder = Path(output) / "radar" / ("signed" if PREFIX == "radar_signed" else {"t20_all": "unsigned_undirected", "cross_time": "cross_time", "directed": "directed"}[scheme])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def key_table(order, label, output, plot_data):
    """The list that goes with the numbered axes: plot_data/synthetic_radar_axes_key.csv and a plain one-page table <output>/radar/synthetic_radar_axes_key.pdf (no colours, no figure)."""
    rows = pd.DataFrame({"axis": range(1, len(order) + 1), "network_type": order, "name": [label[t].replace("\n", ", ") for t in order]})
    rows.to_csv(Path(plot_data) / "synthetic_radar_axes_key.csv", index=False)
    fig = plt.figure(figsize=(5.2, 0.28 * (len(rows) + 2)))
    fig.text(0.02, 1 - 0.3 / fig.get_figheight(), "Axis", fontsize=9, fontweight="bold", va="top")
    fig.text(0.12, 1 - 0.3 / fig.get_figheight(), "Network type (mean over the networks of the type and the 10 replicates)", fontsize=9, fontweight="bold", va="top")
    for k, (n, name) in enumerate(zip(rows.axis, rows.name)):
        y = 1 - (0.3 + 0.28 * (k + 1)) / fig.get_figheight()
        fig.text(0.02, y, str(n), fontsize=9, va="top")
        fig.text(0.12, y, name, fontsize=9, va="top")
    (Path(output) / "radar").mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(output) / "radar" / "synthetic_radar_axes_key.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def legend_figure(scheme, methods, output):
    """The method legend of the radars of one scheme as its own small PDF (the radar itself is 230 pt wide and has no legend)."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.8, label=SCHEMES[scheme] if m == "TwINFER" else LABEL.get(m, m)) for m in methods]
    fig = plt.figure(figsize=(2.4, 0.18 * len(methods) + 0.2))
    fig.legend(handles=handles, loc="center", frameon=False, fontsize=FONT, handlelength=2.0)
    fig.savefig(folder_of(output, scheme) / f"synthetic_{PREFIX}_{scheme}_legend.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def radar(summary, scheme, metric, output, plot_data):
    summary = summary[summary.scheme == scheme]
    chance = METRICS[metric]
    order, label = axis_labels(summary)
    methods = METHODS_DIRECTED if scheme == "directed" else METHODS
    wide = summary.pivot(index="network_type", columns="method", values=metric)[methods].loc[order]
    wide.index = [label[t] for t in order]
    wide.insert(0, "axis", range(1, len(wide) + 1))                    # the axes of the plot are these numbers; the list is synthetic_radar_axes_key.csv / .pdf
    wide.to_csv(plot_data / f"synthetic_{PREFIX}_{scheme}_{metric}.csv")
    angle = np.linspace(0, 2 * np.pi, len(wide), endpoint=False)
    closed = np.r_[angle, angle[:1]]
    fig = plt.figure(figsize=(PAGE, PAGE))                             # exactly 230 x 230 pt (no tight cropping)
    ax = fig.add_axes([0.14, 0.14, 0.72, 0.72], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for m in methods:
        v = wide[m].to_numpy()
        v = np.r_[v, v[:1]]
        twinfer = m == "TwINFER"
        ax.plot(closed, v, color=COLOR[m], lw=1.4 if twinfer else 0.7, zorder=5 if twinfer else 3)
        if twinfer:
            ax.fill(closed, v, color=COLOR[m], alpha=0.12)
    if chance:
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, chance), color="black", ls=(0, (4, 2)), lw=0.8, zorder=6)
    ax.set_xticks(angle)
    ax.set_xticklabels([str(k) for k in wide.axis], fontsize=FONT)
    ax.tick_params(axis="x", pad=2)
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
    fig.savefig(folder_of(output, scheme) / f"synthetic_{PREFIX}_{scheme}_{metric}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    return order, label, methods


# [2026-11-09 replaced by the 230 pt version above (13 x 11.5 in canvas, long axis names, 12 pt text, legend inside); old function kept in the scratchpad backup plot_radar_synthetic_networks.before_230pt.py


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    parser.add_argument("--signed", action="store_true", help="signed scoring (summary_signed_by_type.csv): schemes t20_all (undirected, sign of z_rho_Delta) and directed (sign of rho_cross); files radar_signed_*")
    parser.add_argument("--directed_only", action="store_true", help="only the directed radars (summary_directed_by_type.csv)")
    args = parser.parse_args()
    plot_data, output = Path(args.plot_data), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.signed:
        global PREFIX, METHODS, METHODS_DIRECTED
        PREFIX = "radar_signed"
        # METHODS = ["TwINFER", "PEARSON", "PPCOR", "SCSGL"]                  # only the methods whose output has a sign (PIDC, GENIE3, GRNBoost2 and SCODE give positive weights only)      [2026-11-12: SPEARMAN replaces PEARSON]
        METHODS = ["TwINFER", "SPEARMAN", "PPCOR", "SCSGL"]                  # only the methods whose output has a sign (PIDC, GENIE3, GRNBoost2 and SCODE give positive weights only)
        METHODS_DIRECTED = METHODS
        SCHEMES["t20_all"] = r"TwINFER $z_{\rho_{\Delta}}$ (signed)"
        SCHEMES["cross_time"] = r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ (signed)"
        SCHEMES["directed"] = r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ - $|\rho_{s}|$ (signed)"
        summary = pd.read_csv(plot_data / "summary_signed_by_type.csv").rename(columns={"design": "scheme"})
        summary = summary[summary.set.isin(["six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks"])]
    elif args.directed_only:                                             # directed scoring: summary_directed_by_type.csv (design directed)
        directed = pd.read_csv(plot_data / "summary_directed_by_type.csv").rename(columns={"design": "scheme"})
        summary = pd.concat([directed, cross_only(directed).assign(scheme="cross_time")])
    else:
        summary = pd.read_csv(plot_data / "summary_by_type.csv")
    for scheme in [s for s in SCHEMES if s in set(summary.scheme)]:
        for metric in METRICS:
            order, label, methods = radar(summary, scheme, metric, output, plot_data)
        legend_figure(scheme, methods, output)
        key_table(order, label, output, plot_data)


if __name__ == "__main__":
    main()
