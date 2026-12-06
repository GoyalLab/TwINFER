"""Radar plots whose axes are SCORING SETTINGS (not networks): each axis is one metric averaged over all networks of a benchmark set.

Axes (clockwise from the top): undirected unsigned | undirected signed | directed unsigned | directed signed.
One radar per metric (auprc = raw AUPRC (area under the precision-recall curve, not divided by the base rate); topk_f1 = top-k F1, k = number of true edges) and per set (synthetic, real). All 8 methods on every axis.
Value of an axis = mean over the network types (synthetic: the 25 types = 5 six-gene + 16 cycle-chain-autoreg + 4 pure cycles, each already a mean over its networks x replicates;
real: the 7 networks, each a mean over 10 replicates) of the value in the existing summary tables, every network type counting equally.
Settings and their source tables (TwINFER score in brackets):
  undirected unsigned  synthetic scheme t20_all in summary_by_type.csv | real design same_time in summary_by_network.csv      [|z_rho_Delta|]
  undirected signed    same schemes in summary_signed_by_type.csv / summary_signed_by_network.csv                              [z_rho_Delta with its sign]
  directed unsigned    summary_directed_by_type.csv / summary_directed_by_network.csv, method TwINFER                          [|rho_cross| - |rho_s|]
  directed signed      design directed in summary_signed_by_type.csv / summary_signed_by_network.csv                           [rho_cross with its sign, as in the signed radars]
Methods that give no sign claim activation everywhere (see signed_scoring.py), so they have a signed value too.

Inputs  : <figure>/<set>/plot_data/summary*.csv   (compute_metrics.py, compute_metrics_signed.py)
Outputs : <figure>/<set>/plot_data/<prefix>_radar_metric_means_<metric>.csv (plotted values) and ..._n_networks.csv,
          <final_plots>/benchmarks/<set>/radar/mean_metrics/<prefix>_radar_metric_means_<metric>.pdf and <prefix>_radar_metric_means_legend.pdf
Usage   : source env.sh; python plot_radar_metric_means.py [--set synthetic_network|real_network|both] [--variant one_and_two_time|two_time]   (two_time: all four axes from the two time points, files *_two_time*)
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.colors
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

import twinfer
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"})

# METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]      [2026-11-12: SPEARMAN replaces PEARSON]
METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
# COLOR = {"TwINFER": "#2a78d6", "GENIE3": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100", "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}
#      [2026-11-12 replaced: colour scheme of the reference radar (one orange highlight, one green runner-up, dark blue rest, grey dashed weakest)]
# [2026-11-12 replaced: grey/dashed + hand-picked blues; now a graded hue dark blue -> green over the competitors, ordered by their mean over all 8 axes of both sets (weakest = dark blue, strongest = green); TwINFER orange]
GRADE = ["GENIE3", "SCODE", "PIDC", "GRNBOOST2", "SCSGL", "SPEARMAN", "PPCOR"]      # placeholder order; main() re-sorts it by the data (weakest first)
_stops = ["#1B2A6B", "#285C9A", "#2E8A93", "#4FA56B"]                              # dark blue -> blue -> teal -> green
_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue_green", _stops)


def set_colors(order):
    """Smooth blue -> green gradient over the competitors in `order` (weakest first); TwINFER orange."""
    global GRADE
    GRADE = list(order)
    COLOR.update({m: matplotlib.colors.to_hex(_cmap(i / (len(order) - 1))) for i, m in enumerate(order)})


COLOR = {}
set_colors(GRADE)
COLOR["TwINFER"] = "#C97B2E"
STYLE = {}                                                                         # all solid
# LABEL = {"GRNBOOST2": "GRNBoost2"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
AXES = ["Undirected\nunsigned", "Undirected\nsigned", "Directed\nunsigned", "Directed\nsigned"]
# METRICS = {"auprc_x": 1.0, "topk_f1": None}      [2026-11-12 replaced: raw AUPRC, no chance circle (the random-ranking level differs per network)]
METRICS = {"auprc": None, "topk_f1": None}
PAGE = 230.0 / 72.0
FONT = 6

# per set: prefix, network column, then for each axis (file, filter column, filter value, method filter)
SETS = {
    "synthetic_network": ("synthetic", "network_type", [("replicates.csv", "scheme", "t20_all"), ("replicates_signed.csv", "design", "t20_all"),
                                                         ("replicates_directed.csv", "design", "directed"), ("replicates_signed.csv", "design", "directed")]),
    "real_network": ("real", "network", [("replicates.csv", "design", "same_time"), ("replicates_signed.csv", "design", "same_time"),
                                         ("replicates_directed.csv", "design", "cross_12000"), ("replicates_signed.csv", "design", "directed")]),
}


# variant two_time: the two UNDIRECTED axes also use the two-time-point runs (compute_metrics_undirected_two_time.py); the directed axes are the same
SETS_TWO_TIME = {name: (prefix, col, [("replicates_undirected_two_time.csv", "design", "undirected_two_time"), ("replicates_signed_undirected_two_time.csv", "design", "undirected_two_time")] + src[2:])
                 for name, (prefix, col, src) in SETS.items()}


def means(plot_data, net_col, sources):
    """DataFrame (method x axis) per metric and the number of network types per axis."""
    out = {m: pd.DataFrame(index=METHODS, columns=AXES, dtype=float) for m in METRICS}
    counts = {}
    for axis, (file, col, value) in zip(AXES, sources):
        d = pd.read_csv(plot_data / file)
        d = d[(d[col] == value) & d.method.isin(METHODS)]                      # drops the extra 'TwINFER |rho_cross|' line of the directed tables
        counts[axis.replace("\n", " ")] = d[net_col].nunique()
        for metric in METRICS:
            per_net = d.groupby([net_col, "method"])[metric].mean().unstack()[METHODS]      # replicates -> network type
            out[metric][axis] = per_net.mean(axis=0)                           # every network type counts equally
            # random predictor: AUPRC of a random ranking = base rate; top-k F1 of a random top-k (k = number of true items) = base rate too; base rate averaged like the metrics (network types equal)
            out[metric].loc["Random", axis] = d[d.method == "TwINFER"].groupby(net_col).base_rate.mean().mean()
    return out, counts


def draw(table, metric, path):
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
    for artist in fig.findobj():                                               # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


SUB = ["Undirected\nunsigned", "Undirected\nsigned", "Directed\nunsigned", "Directed\nsigned"]
GROUPS = [("auprc", "AUPRC"), ("topk_f1", "Top-k F1")]


# def draw_grouped(tables, path):      [2026-11-23: outer ring per set, see RMAX]
RMAX = {"real_network": 0.8}      # [2026-11-23 added] outermost ring per set (real: all means <= 0.71); other sets keep 1.0


def draw_grouped(tables, path, ymax=1.0):
    """One radar per set: 8 axes = the 4 settings of AUPRC (right half) then the 4 settings of top-k F1 (left half); ONE circle (outer ring, shared scale: both metrics run 0 to 1)."""
    n = 8
    angle = (np.arange(n) + 0.5) * 2 * np.pi / n                               # AUPRC axes at 22.5 ... 157.5 deg (centre 90), F1 axes at 202.5 ... 337.5 (centre 270)
    closed = np.r_[angle, angle[:1]]
    wide = pd.concat([tables[m].set_axis(range(4 * i, 4 * i + 4), axis=1) for i, (m, _) in enumerate(GROUPS)], axis=1)
    # [2026-11-15 added: the F1 half is drawn mirrored (clockwise from the bottom: directed signed ... undirected unsigned), so BOTH halves read undirected unsigned, undirected signed,
    #  directed unsigned, directed signed from top to bottom; only the drawing order changes, `wide` (returned, saved as csv) keeps its column order]
    drawn = wide[[0, 1, 2, 3, 7, 6, 5, 4]]
    # [2026-11-12 changed: 230 x 230 pt page with a 0.52 axes left a wide white margin; now 230 x 200 pt and a larger circle (radius 66 pt)]
    # W, H, R = 230.0, 200.0, 66.0      [2026-11-12: the group arcs cut through the side labels; wider page, smaller circle, arcs further out]
# W, H, R = 236.0, 206.0, 60.0      [2026-11-12: circular group arcs left a wide empty band above and below the labels; straight brackets on the left / right edge instead, shorter page]
# W, H, R = 236.0, 182.0, 60.0      [2026-11-12: circle too small for the bracket frame (mostly empty)]
# W, H, R = 236.0, 182.0, 69.0      [2026-11-12: side brackets widened the page; group names now sit in the empty top corners]
    W, H, R = 214.0, 190.0, 69.0
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([(W / 2 - R) / W, (H / 2 - R) / H, 2 * R / W, 2 * R / H], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for m in METHODS:
        # v = np.r_[wide.loc[m].to_numpy(), wide.loc[m].to_numpy()[:1]]      [2026-11-15: drawn order, see `drawn`]
        v = np.r_[drawn.loc[m].to_numpy(), drawn.loc[m].to_numpy()[:1]]
        t = m == "TwINFER"
        ax.plot(closed, v, color=COLOR[m], lw=1.6 if t else 0.9, ls=STYLE.get(m, "-"), zorder=5 if t else 3)
        # if t:
        #     ax.fill(closed, v, color=COLOR[m], alpha=0.12)      [2026-11-12 removed: no shading]
    v = np.r_[drawn.loc["Random"].to_numpy(), drawn.loc["Random"].to_numpy()[:1]]      # random predictor: grey, dashed [2026-11-15: wide -> drawn]
    ax.plot(closed, v, color="#8C8C8C", lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.set_xticks(angle)
    # ax.set_xticklabels(SUB * 2, fontsize=FONT)      [2026-11-15: F1 half mirrored]
    ax.set_xticklabels(SUB + SUB[::-1], fontsize=FONT)
    ax.tick_params(axis="x", pad=3)
    ax.grid(linewidth=0.5, color="#C8C8C8")                                   # concentric rings at 0.2 ... 1.0, light grey
    ax.xaxis.grid(True, linewidth=0.5, color="#8C8C8C")                       # spokes, darker grey
    ax.spines["polar"].set_linewidth(0.5)
    ax.spines["polar"].set_color("#C8C8C8")
    # [2026-11-12 replaced: single outer ring at the next 0.1 above the largest value]
    # ymax = 1.0      [2026-11-23: passed in, RMAX]
    ax.set_ylim(0, ymax)
    # ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])      [2026-11-23: rings every 0.2 up to ymax]
    ax.set_rticks(list(np.round(np.arange(0.2, ymax + 1e-9, 0.2), 1)))
    ax.set_rlabel_position(0)
    ax.tick_params(axis="y", labelsize=FONT)
    # [2026-11-12 replaced: circular arcs at 1.78 R]
    # for centre, (_, name) in zip((np.pi / 2, 3 * np.pi / 2), GROUPS):
    #     (arc + text, see git history / the 2026-11-12 handoff)
    # [2026-11-12 replaced: straight brackets on the left / right edge + rotated names]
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
    handles = [Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.9, ls=STYLE.get(m, "-"), label=LABEL.get(m, m)) for m in ["TwINFER"] + GRADE[::-1]]      # legend in gradient order: TwINFER, then green (strongest) to dark blue (weakest)
    handles.append(Line2D([], [], color="#8C8C8C", lw=0.9, ls=(0, (4, 2)), label="Random predictor"))
    fig = plt.figure(figsize=(1.6, 0.18 * len(METHODS) + 0.2))
    fig.legend(handles=handles, loc="center", frameon=False, fontsize=FONT, handlelength=2.0)
    fig.savefig(path, format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="both", choices=["both"] + list(SETS))      # [--variant: see below]
    parser.add_argument("--variant", default="one_and_two_time", choices=["one_and_two_time", "two_time"],
                        help="one_and_two_time (default): undirected axes from one time point (20 h), directed axes from two; two_time: all four axes from the two time points (files *_two_time)")
    # [2026-12-03 added] other synthetic folders (12k-clone set); defaults = the final 6k folders. The colour gradient still pools both sets (the real set from its final plot_data).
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
    pooled = 0
    for name in SETS_USED:                                                           # gradient order: mean over all 8 axes of both sets, weakest first (always both sets, so the colours agree)
        # t, _ = means(ROOT / "final_figure_data" / "benchmarks" / name / "plot_data", SETS_USED[name][1], SETS_USED[name][2])      [2026-12-03 replaced: PLOT_DATA]
        t, _ = means(PLOT_DATA[name], SETS_USED[name][1], SETS_USED[name][2])
        pooled = pooled + pd.concat([t["auprc"], t["topk_f1"]], axis=1).mean(axis=1)
    set_colors(list(pooled.drop(["TwINFER", "Random"]).sort_values().index))
    print("gradient order (weakest -> strongest):", GRADE)
    for name in (SETS_USED if args.set == "both" else [args.set]):
        prefix, net_col, sources = SETS_USED[name]
        # plot_data = ROOT / "final_figure_data" / "benchmarks" / name / "plot_data"      [2026-12-03 replaced: PLOT_DATA / OUTPUT]
        # folder = ROOT / "final_plots" / "benchmarks" / name / "radar" / "mean_metrics"
        plot_data = PLOT_DATA[name]
        folder = OUTPUT[name] / "radar" / "mean_metrics"
        folder.mkdir(parents=True, exist_ok=True)
        tables, counts = means(plot_data, net_col, sources)
        pd.Series(counts, name="n_network_types").to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}_n_networks.csv")
        # [2026-11-12 replaced: one radar per metric -> one grouped radar per set (AUPRC and top-k F1 on the same circle)]
        for metric, table in tables.items():
            t = table.copy()
            t.columns = [c.replace("\n", " ") for c in t.columns]
            t.to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}_{metric}.csv")
        # wide = draw_grouped(tables, folder / f"{prefix}_radar_metric_means{suffix}.pdf")      [2026-11-23: RMAX]
        wide = draw_grouped(tables, folder / f"{prefix}_radar_metric_means{suffix}.pdf", ymax=RMAX.get(name, 1.0))
        wide.columns = [f"{g} - {SUB[i % 4]}".replace("\n", " ") for i, g in enumerate([GROUPS[0][1]] * 4 + [GROUPS[1][1]] * 4)]
        wide.to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}.csv")
        legend(folder / f"{prefix}_radar_metric_means{suffix}_legend.pdf")


if __name__ == "__main__":
    main()
