"""Radar plot of the mean performance over all networks of a benchmark set.

Each axis is one way of scoring: undirected or directed, unsigned or signed, for AUPRC (right half) and top-k F1 (left half).
The value is the mean over the network types (25 synthetic types, 7 real networks), each counting equally. The grey dashed line is
a random ranking.
TwINFER score: |z_rho_Delta| (undirected), z-score of |rho_dag| - |rho_s| (directed); signed axes also need the right sign.
  --variant one_and_two_time   undirected axes from one time point (20 h), directed axes from 1 h and 20 h
  --variant two_time           all axes from 1 h and 20 h; undirected TwINFER score |rho_dag|

Input     <plot_data>/replicates*.csv    (compute_metrics.py, compute_metrics_signed.py, compute_metrics_undirected_two_time.py)
Output    <plot_data>/<prefix>_radar_metric_means[_two_time]*.csv    plotted values
          <final_plots>/benchmarks/<set>/radar/mean_metrics/<prefix>_radar_metric_means[_two_time].pdf and _legend.pdf
Example   source env.sh; python3 plot_radar_metric_means.py --set real_network --variant two_time
"""
# %% Imports
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

import twinfer
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update(
    {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"}
)

METHODS = ["TwINFER", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
# Fixed order (last = strongest) and colours of the other methods, so that a method looks the same in every figure.
GRADE = ["GENIE3_JITTER", "SCODE", "SCSGL", "PIDC", "SPEARMAN", "GRNBOOST2", "PPCOR"]
COLOR = {
    "TwINFER": "#C97B2E",
    "PPCOR": "#4FA56B",
    "GRNBOOST2": "#3F987F",
    "SPEARMAN": "#2E8A93",
    "PIDC": "#2B7396",
    "SCSGL": "#285C9A",
    "SCODE": "#214382",
    "GENIE3_JITTER": "#1B2A6B",
}


STYLE = {}                                                                         # line styles; default solid
LABEL = {"GENIE3_JITTER": "GENIE3 (jitter)", "SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}
AXES = ["Undirected\nunsigned", "Undirected\nsigned", "Directed\nunsigned", "Directed\nsigned"]
METRICS = {"auprc": None, "topk_f1": None}
PAGE = 230.0 / 72.0
FONT = 6

# per set: prefix, network column, then for each axis (file, filter column, filter value, method filter)
SETS = {
    "synthetic_network": ("synthetic", "network_type", [("replicates.csv", "scheme", "t20_all"), ("replicates_signed.csv", "design", "t20_all"),
                                                         ("replicates_directed.csv", "design", "directed"), ("replicates_signed.csv", "design", "directed")]),
    "real_network": ("real", "network", [("replicates.csv", "design", "same_time"), ("replicates_signed.csv", "design", "same_time"),
                                         ("replicates_directed.csv", "design", "two_time_points"), ("replicates_signed.csv", "design", "directed")]),
}

# variant two_time: the undirected axes also use 1 h and 20 h
SETS_TWO_TIME = {
    name: (
        prefix,
        col,
        [
            ("replicates_undirected_two_time.csv", "design", "undirected_two_time"),
            ("replicates_signed_undirected_two_time.csv", "design", "undirected_two_time"),
        ]
        + src[2:],
    )
    for name, (prefix, col, src) in SETS.items()
}


# %% Functions
def means(plot_data, net_col, sources):
    """Mean of every metric per method and axis (one table per metric), and the number of network types per axis."""
    out = {m: pd.DataFrame(index=METHODS, columns=AXES, dtype=float) for m in METRICS}
    counts = {}
    for axis, (file, col, value) in zip(AXES, sources):
        d = pd.read_csv(plot_data / file)
        d = d[(d[col] == value) & d.method.isin(METHODS)]
        counts[axis.replace("\n", " ")] = d[net_col].nunique()
        for metric in METRICS:
            per_net = d.groupby([net_col, "method"])[metric].mean().unstack()[METHODS]      # replicates -> network type
            out[metric][axis] = per_net.mean(axis=0)                           # every network type counts equally
            # a random ranking has AUPRC and top-k F1 equal to the base rate
            out[metric].loc["Random", axis] = d[d.method == "TwINFER"].groupby(net_col).base_rate.mean().mean()
    return out, counts


def draw(table, metric, path):
    """Draw one radar plot of the mean of a metric per method over the axes and save it as PDF."""
    angle = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False)
    closed = np.r_[angle, angle[:1]]
    fig = plt.figure(figsize=(PAGE, PAGE))
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for m in METHODS:
        v = np.r_[table.loc[m].to_numpy(), table.loc[m].to_numpy()[:1]]
        t = m == "TwINFER"
        ax.plot(closed, v, color=COLOR[m], lw=1.4 if t else 0.7, zorder=5 if t else 3)
        if t:
            ax.fill(closed, v, color=COLOR[m], alpha=0.12)
    if METRICS[metric]:
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, METRICS[metric]), color="black", ls=(0, (4, 2)), lw=0.8, zorder=6)
    ax.set_xticks(angle)
    ax.set_xticklabels(AXES, fontsize=FONT)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", labelsize=FONT)
    ax.grid(axis="y", visible=False)                                           # one circle only: the outer ring (the radial axes stay)
    ax.grid(axis="x", linewidth=0.4)
    ax.spines["polar"].set_linewidth(0.5)
    ymax = float(np.ceil(np.nanmax(table.to_numpy()) * 10) / 10)               # outer ring = next 0.1 above the largest value
    ax.set_ylim(0, ymax)
    ax.set_rticks([ymax])
    ax.set_rlabel_position(360 - 180 / len(angle))
    ax.set_facecolor("none")
    for artist in fig.findobj():                                               # no clipping masks, so the PDF is easy to edit
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


SUB = ["Undirected\nunsigned", "Undirected\nsigned", "Directed\nunsigned", "Directed\nsigned"]
GROUPS = [("auprc", "AUPRC"), ("topk_f1", "Top-k F1")]


RMAX = {"real_network": 0.8}


def draw_grouped(tables, path, ymax=1.0):
    """Radar plot of one set: the four scorings of AUPRC on the right half, those of top-k F1 on the left half."""
    n = 8
    # AUPRC axes at 22.5 ... 157.5 deg (centre 90), F1 axes at 202.5 ... 337.5 (centre 270)
    angle = (np.arange(n) + 0.5) * 2 * np.pi / n
    closed = np.r_[angle, angle[:1]]
    wide = pd.concat([tables[m].set_axis(range(4 * i, 4 * i + 4), axis=1) for i, (m, _) in enumerate(GROUPS)], axis=1)
    drawn = wide[[0, 1, 2, 3, 7, 6, 5, 4]]
    W, H, R = 214.0, 190.0, 69.0
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([(W / 2 - R) / W, (H / 2 - R) / H, 2 * R / W, 2 * R / H], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for m in METHODS:
        v = np.r_[drawn.loc[m].to_numpy(), drawn.loc[m].to_numpy()[:1]]
        t = m == "TwINFER"
        ax.plot(closed, v, color=COLOR[m], lw=1.6 if t else 0.9, ls=STYLE.get(m, "-"), zorder=5 if t else 3)
    v = np.r_[drawn.loc["Random"].to_numpy(), drawn.loc["Random"].to_numpy()[:1]]    # random ranking
    ax.plot(closed, v, color="#8C8C8C", lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.set_xticks(angle)
    ax.set_xticklabels(SUB + SUB[::-1], fontsize=FONT)
    ax.tick_params(axis="x", pad=3)
    ax.grid(linewidth=0.5, color="#C8C8C8")                                   # concentric rings at 0.2 ... 1.0, light grey
    ax.xaxis.grid(True, linewidth=0.5, color="#8C8C8C")                       # spokes, darker grey
    ax.spines["polar"].set_linewidth(0.5)
    ax.spines["polar"].set_color("#C8C8C8")
    ax.set_ylim(0, ymax)
    ax.set_rticks(list(np.round(np.arange(0.2, ymax + 1e-9, 0.2), 1)))
    ax.set_rlabel_position(0)
    ax.tick_params(axis="y", labelsize=FONT)
    from matplotlib.lines import Line2D
    for side, (_, name) in zip((1, -1), GROUPS):                              # right half = AUPRC (top-right corner), left half = top-k F1 (top-left corner)
        cx = W / 2 + side * 76.0
        fig.text(cx / W, (H - 9.0) / H, name, ha="center", va="center", fontsize=FONT + 2, fontweight="bold")
        fig.add_artist(Line2D([(cx - 24) / W, (cx + 24) / W], [(H - 17.0) / H] * 2, transform=fig.transFigure, color="black", lw=0.5))
    ax.set_facecolor("none")
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    return wide


def legend(path):
    """Save the method legend (including the random predictor) as its own PDF."""
    handles = [
        Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.9, ls=STYLE.get(m, "-"), label=LABEL.get(m, m)) for m in ["TwINFER"] + GRADE[::-1]
    ]
    handles.append(Line2D([], [], color="#8C8C8C", lw=0.9, ls=(0, (4, 2)), label="Random predictor"))
    fig = plt.figure(figsize=(1.6, 0.18 * len(METHODS) + 0.2))
    fig.legend(handles=handles, loc="center", frameon=False, fontsize=FONT, handlelength=2.0)
    fig.savefig(path, format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="both", choices=["both"] + list(SETS))
    parser.add_argument("--variant", default="one_and_two_time", choices=["one_and_two_time", "two_time"],
                        help="time points of the undirected axes: 20 h, or 1 h and 20 h")
    parser.add_argument("--synthetic_plot_data", default=None, help="default <final_figure_data>/benchmarks/synthetic_network/plot_data")
    parser.add_argument("--synthetic_output", default=None, help="default <final_plots>/benchmarks/synthetic_network (PDFs go to <output>/radar/mean_metrics)")
    args = parser.parse_args()
    PLOT_DATA = {name: ROOT / "final_figure_data" / "benchmarks" / name / "plot_data" for name in SETS}
    OUTPUT = {name: ROOT / "final_plots" / "benchmarks" / name for name in SETS}
    if args.synthetic_plot_data:
        PLOT_DATA["synthetic_network"] = Path(args.synthetic_plot_data)
    if args.synthetic_output:
        OUTPUT["synthetic_network"] = Path(args.synthetic_output)
    SETS_USED = SETS_TWO_TIME if args.variant == "two_time" else SETS
    suffix = "_two_time" if args.variant == "two_time" else ""
    for name in (SETS_USED if args.set == "both" else [args.set]):
        prefix, net_col, sources = SETS_USED[name]
        plot_data = PLOT_DATA[name]
        folder = OUTPUT[name] / "radar" / "mean_metrics"
        folder.mkdir(parents=True, exist_ok=True)
        tables, counts = means(plot_data, net_col, sources)
        pd.Series(counts, name="n_network_types").to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}_n_networks.csv")
        for metric, table in tables.items():
            t = table.copy()
            t.columns = [c.replace("\n", " ") for c in t.columns]
            t.to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}_{metric}.csv")
        wide = draw_grouped(tables, folder / f"{prefix}_radar_metric_means{suffix}.pdf", ymax=RMAX.get(name, 1.0))
        wide.columns = [f"{g} - {SUB[i % 4]}".replace("\n", " ") for i, g in enumerate([GROUPS[0][1]] * 4 + [GROUPS[1][1]] * 4)]
        wide.to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}.csv")
        legend(folder / f"{prefix}_radar_metric_means{suffix}_legend.pdf")


# %% Main
if __name__ == "__main__":
    main()
