"""Radar plots of TwINFER and the other methods on the synthetic networks: AUPRC x base rate and top-k F1.

Each axis is a network type (mean over its networks and simulations). The axes are numbered; synthetic_radar_axes_key.pdf lists the
network types. AUPRC x base rate: the dashed circle at 1.0 is a random ranking.
  default          one time point, unordered pairs; TwINFER score |z_rho_Delta|
  --directed_only  1 h and 20 h, ordered pairs; TwINFER score = z-score of |rho_dag| - |rho_s|
  --signed         both of the above with the sign of the edge, for the methods whose scores have a sign

Input     <plot_data>/summary_by_type.csv, summary_directed_by_type.csv or summary_signed_by_type.csv
Output    <plot_data>/synthetic_radar[_signed]_<scheme>_<metric>.csv    plotted values
          <output>/radar/{unsigned_undirected,directed,signed}/synthetic_radar[_signed]_<scheme>_<metric>.pdf and _legend.pdf
Example   source env.sh; python plot_radar_synthetic_networks.py --plot_data <plot_data_12k_clones> --directed_only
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

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

METHODS = ["TwINFER", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
COLOR = {"TwINFER": "#2a78d6", "GENIE3_JITTER": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100",
         "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}
LABEL = {"GENIE3_JITTER": "GENIE3 (jitter)", "SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}
METHODS_DIRECTED = METHODS
SCHEMES = {"t20_all": r"TwINFER $|z_{\hat{\rho}_{\Delta}}|$",
           "directed": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}| - |\hat{\rho}_{s}|$"}   # scheme: legend name of TwINFER
SWEEP = {"grn_n6_e5_pos100_density": "6 genes, 5 edges\nAll positive", "grn_n6_e9_pos100_center": "6 genes, 9 edges\nAll positive",
         "grn_n6_e13_pos100_density": "6 genes, 13 edges\nAll positive", "grn_n6_e9_pos0_sign_ratio": "6 genes, 9 edges\nAll negative",
         "grn_n6_e9_pos50_sign_ratio": "6 genes, 9 edges\n50% positive"}
PREFIX = "radar"                                       # "radar_signed" with --signed
METRICS = {"auprc_x": 1.0, "topk_f1": None}          # metric: value of the dashed chance circle (none for top-k F1)


# %% Functions
def mixed_key(network_type):
    """Tuple (genes, edges, cycle, autoregulation) read from a mixed network name ``grn_n<g>_e<e>_c<c>_a<a>_pos50``."""
    return tuple(map(int, re.match(r"grn_n(\d+)_e(\d+)_c(\d+)_a(\d+)_pos50", network_type).groups()))


def axis_labels(summary):
    """Order and labels of the radar axes: sweep networks, the pure cycles and the mixed networks; returns (order, label)."""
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


# %% Run
PAGE = 230.0 / 72.0                                    # 230 pt wide (and high); every font size below is in real points
FONT = 6                                               # numbers on the axes, value numbers and legend: one size


def folder_of(output, scheme):
    """Output folder of the radar plots of a scheme (created if missing)."""
    folder = Path(output) / "radar" / ("signed" if PREFIX == "radar_signed" else {"t20_all": "unsigned_undirected", "directed": "directed"}[scheme])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def key_table(order, label, output, plot_data):
    """Write the network type of every numbered axis: <plot_data>/synthetic_radar_axes_key.csv and a one-page PDF."""
    rows = pd.DataFrame({"axis": range(1, len(order) + 1), "network_type": order, "name": [label[t].replace("\n", ", ") for t in order]})
    rows.to_csv(Path(plot_data) / "synthetic_radar_axes_key.csv", index=False)
    fig = plt.figure(figsize=(5.2, 0.28 * (len(rows) + 2)))
    fig.text(0.02, 1 - 0.3 / fig.get_figheight(), "Axis", fontsize=9, fontweight="bold", va="top")
    fig.text(
        0.12, 1 - 0.3 / fig.get_figheight(), "Network type (mean over the networks of the type and the 10 replicates)", fontsize=9, fontweight="bold", va="top"
    )
    for k, (n, name) in enumerate(zip(rows.axis, rows.name)):
        y = 1 - (0.3 + 0.28 * (k + 1)) / fig.get_figheight()
        fig.text(0.02, y, str(n), fontsize=9, va="top")
        fig.text(0.12, y, name, fontsize=9, va="top")
    (Path(output) / "radar").mkdir(parents=True, exist_ok=True)
    fig.savefig(
        Path(output) / "radar" / "synthetic_radar_axes_key.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True
    )
    plt.close(fig)


def legend_figure(scheme, methods, output):
    """The method legend of the radars of one scheme as its own small PDF (the radar itself is 230 pt wide and has no legend)."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.8, label=SCHEMES[scheme] if m == "TwINFER" else LABEL.get(m, m)) for m in methods]
    fig = plt.figure(figsize=(2.4, 0.18 * len(methods) + 0.2))
    fig.legend(handles=handles, loc="center", frameon=False, fontsize=FONT, handlelength=2.0)
    fig.savefig(
        folder_of(output, scheme) / f"synthetic_{PREFIX}_{scheme}_legend.pdf",
        format="pdf",
        bbox_inches="tight",
        facecolor="none",
        edgecolor="none",
        transparent=True,
    )
    plt.close(fig)


def radar(summary, scheme, metric, output, plot_data):
    """Radar plot of one metric for a scheme: one polygon per method across the networks, with the chance level; saves the values and the figure."""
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
    if metric == "auprc_x":
        ax.set_rticks(list(np.arange(1, ymax, 1.0)) if ymax <= 6 else [1.0] + list(np.arange(2, ymax, 2.0)))
    else:
        ax.set_rticks(np.arange(0.2, ymax, 0.2))
    ax.set_rlabel_position(360 - 180 / len(angle))                     # value labels in the gap between the last and the first axis
    ax.set_facecolor("none")
    for artist in fig.findobj():                                       # no clipping masks, so the PDF is easy to edit
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(folder_of(output, scheme) / f"synthetic_{PREFIX}_{scheme}_{metric}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    return order, label, methods


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    parser.add_argument(
        "--signed",
        action="store_true",
        help="signed scoring (summary_signed_by_type.csv): t20_all (undirected, sign of z_rho_Delta) and directed (sign of rho_dag); "
        "files radar_signed_*",
    )
    parser.add_argument("--directed_only", action="store_true", help="only the directed radars (summary_directed_by_type.csv)")
    args = parser.parse_args()
    plot_data, output = Path(args.plot_data), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.signed:
        global PREFIX, METHODS, METHODS_DIRECTED
        PREFIX = "radar_signed"
        METHODS = ["TwINFER", "SPEARMAN", "PPCOR", "SCSGL"]                  # the methods whose scores have a sign
        METHODS_DIRECTED = METHODS
        SCHEMES["t20_all"] = r"TwINFER $z_{\hat{\rho}_{\Delta}}$ (signed)"
        SCHEMES["directed"] = r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ - $|\hat{\rho}_{s}|$ (signed)"
        summary = pd.read_csv(plot_data / "summary_signed_by_type.csv").rename(columns={"design": "scheme"})
        summary = summary[summary.set.isin(["six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks"])]
    elif args.directed_only:
        summary = pd.read_csv(plot_data / "summary_directed_by_type.csv").rename(columns={"design": "scheme"})
    else:
        summary = pd.read_csv(plot_data / "summary_by_type.csv")
    for scheme in [s for s in SCHEMES if s in set(summary.scheme)]:
        for metric in METRICS:
            order, label, methods = radar(summary, scheme, metric, output, plot_data)
        legend_figure(scheme, methods, output)
        key_table(order, label, output, plot_data)


# %% Main
if __name__ == "__main__":
    main()
