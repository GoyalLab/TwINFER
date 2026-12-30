"""Co-expressed pairs without a true edge, and the direction of the calls: TwINFER against the other methods. One figure per network set, or both sets together.

Left panel, among the co-expressed gene pairs (Spearman p < 0.01, one cell per clone)
    specificity    share of the pairs without a true edge that a method does not call
    sensitivity    share of the pairs with a true edge that it calls
    The figure of all networks shows the first of these only, over all pairs of both sets, with the standard error of a bootstrap over the network types.
Right panel
    precision of the directed calls, for the methods that give a direction. Grey dashed line: random calls.
Every method calls its k best pairs, k = number of true edges. "TwINFER (thresholded)" calls the pairs in scenario 2 or 3 instead.
Bars are means over the network types (25 synthetic, 7 real), error bars the standard error of the mean. Order and colours are those of the radar plots.

Input
    <plot_data>/nonedge_correlated_allpairs_<set>_oneclone.csv                 written by nonedge_correlated_pairs.py
    <plot_data>/summary_directed_by_{type,network}.csv                         written by compute_metrics.py
    <plot_data>/<set>_radar_metric_means_topk_f1.csv                           written by plot_radar_metric_means.py
Output
    <set>_nonedge_and_direction_250pt_45deg.pdf or all_networks_nonedge_and_direction_250pt_45deg.pdf, and the plotted values as csv
Example
    source env.sh
    python3 plot_nonedge_and_direction.py --synthetic_plot_data <plot_data> --synthetic_output <folder>
    python3 plot_nonedge_and_direction.py --all_networks --synthetic_plot_data <plot_data>
"""
# %% Imports
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
from paper_analysis.benchmarks.real_network.plot_code import plot_radar_real_networks as radar  # method order and colours of the radar plots


# %% Settings
METHODS = ["GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
NAME = {"GRNBOOST2": "GRNBoost2", "GENIE3_JITTER": "GENIE3 (jitter)"}
ORDER_RIGHT = ["TwINFER", "GENIE3 (jitter)", "GRNBoost2", "SCODE"]                # the methods that give a direction
FONT, H = 6, 150.0                                                               # font size and page height in pt
BOTTOM, HEIGHT = 62.0, 80.0                                                      # bottom and height of the panels in pt


# %% Functions
def finish(ax):
    """Common axis style: y from 0 to 1.05 with ticks every 0.2, no top and right spines, thin left and bottom spines, transparent background."""
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", labelsize=FONT, length=1.5, width=0.4, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.4)
    ax.set_facecolor("none")


def rotated(ax, labels):
    """Set the x tick labels rotated by 45 degrees."""
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=FONT)


def key(m):
    """Name of a method in the plot data: its radar label, except SPEARMAN."""
    return m if m == "SPEARMAN" else radar.LABEL.get(m, m)


def radar_style():
    """bar order and colours as in the radar plots: TwINFER (orange) first, then the competitors strongest -> weakest on the radar's gradient
    (load_mean_metrics_style of plot_radar_real_networks.py); TwINFER (thresholded) = 'TwINFER regulation', same orange as TwINFER."""
    radar.load_mean_metrics_style()
    competitors = [m for m in radar.GRADE[::-1] if m != "SPEARMAN"]
    colour = {"TwINFER regulation": radar.COLOR["TwINFER"], "TwINFER": radar.COLOR["TwINFER"]}
    colour.update({key(m): radar.COLOR[m] for m in competitors})
    left = ["TwINFER regulation", "TwINFER top-k"] + [f"{key(m)} top-k" for m in competitors]
    right = ["TwINFER"] + [key(m) for m in competitors if key(m) in ORDER_RIGHT]
    return left, right, colour


# %% Run
PLOT_DATA = {}  # folder -> plot_data folder used in place of the default of plot_dir (--synthetic_plot_data)
OUTPUT = {}  # folder -> PDF folder overriding <final_plots>/benchmarks/<folder>/nonedge_correlated (--synthetic_output)


def plot_dir(folder):
    """Folder of the plot data of a network set (the given override, else the default folder)."""
    return PLOT_DATA.get(folder, FIGURE / folder / "plot_data")


def corrected_radar_weight(name, folder, groups):
    """Share of the co-expressed non-edge pairs that each method does not call, for every network type.

    Input     nonedge_correlated_allpairs_<set>_oneclone.csv; a type is the network name without _networkN (25 synthetic) or the network (7 real)
    Output    one row per type and method: fraction_corrected = 1 - n_pairs_method / n_pairs_all, with n_pairs_all = all co-expressed
              non-edge pairs of the type (all networks and replicates) and n_pairs_method = those that the method calls
    """
    d = pd.read_csv(plot_dir(folder) / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d["cn"] = d.correlated.astype(bool) & ~d.edge.astype(bool)
    d["type"] = d.network.str.replace(r"_network\d+$", "", regex=True) if name == "synthetic" else d.network
    calls = {"TwINFER regulation": d.scenario.isin([2, 3]), "TwINFER top-k": d.in_topk_TwINFER.astype(bool), "SPEARMAN top-k": d.in_topk_SPEARMAN.astype(bool)}
    calls.update({NAME.get(m, m) + " top-k": d[f"in_topk_{m}"].astype(bool) for m in METHODS})
    # co-expressed non-edges called, summed over the networks and the 10 replicates of the type
    n = {g: d[m].groupby("type").cn.sum() for g, m in calls.items()}
    n_all = d[d.cn].groupby("type").size()                               # all co-expressed non-edge pairs of the type (every run), independent of any method
    rows = []
    for g in groups:
        nm = n[g].reindex(n_all.index, fill_value=0)
        for typ in n_all.index:
            rows.append(dict(type=typ, group=g, fraction_corrected=1 - nm[typ] / n_all[typ], n_pairs_method=int(nm[typ]), n_pairs_all=int(n_all[typ])))
    return pd.DataFrame(rows)


def bars_sem(ax, order, df, col, colour):
    """One bar per method: mean over the network types with its standard error. Types without a value are skipped."""
    for i, g in enumerate(order):
        v = df[df.group == g][col].dropna().to_numpy()
        ax.bar(i, v.mean(), width=0.7, color=colour[g.replace(" top-k", "")], edgecolor="black", linewidth=0.5)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="black", lw=0.5, capsize=1.2, capthick=0.5, zorder=3)


def directed_by_type(name, folder, order_right):
    """Directed top-k precision of every method and network type, and the level of random calls.

    Input     summary_directed_by_type.csv or summary_directed_by_network.csv; <set>_radar_metric_means_topk_f1.csv (row Random)
    Output    table with group, type, precision and n_runs; the random level
    With k = number of true edges, precision, recall and F1 are equal for these methods, so these are the values of the radar plot.
    """
    plot_data = plot_dir(folder)
    if name == "synthetic":
        d = pd.read_csv(plot_data / "summary_directed_by_type.csv").rename(columns={"network_type": "type"})
    else:
        d = pd.read_csv(plot_data / "summary_directed_by_network.csv").rename(columns={"network": "type"})
    d["group"] = d.method.map(lambda m: key(m))
    d = d[d.group.isin(order_right)][["group", "type", "topk_precision", "n_runs"]].rename(columns={"topk_precision": "precision"})
    rnd = pd.read_csv(plot_data / f"{name}_radar_metric_means_topk_f1.csv", index_col=0).loc["Random", "Directed unsigned"]
    return d, float(rnd)


def pooled_bootstrap(corr, groups, n_boot=2000, seed=0):
    """Share of all co-expressed non-edge pairs that a method does not call, counted over every network and replicate.

    Input     corr: table of corrected_radar_weight
    Output    one row per method: 1 - sum(n_pairs_method) / sum(n_pairs_all), its bootstrap standard error and 95 % interval
    The bootstrap draws the network types with replacement n_boot times, with the same draws for every method.
    """
    rng = np.random.RandomState(seed)
    types = sorted(corr.type.unique())
    idx = rng.randint(0, len(types), size=(n_boot, len(types)))
    rows = []
    for g in groups:
        c = corr[corr.group == g].set_index("type").reindex(types)
        nm, na = c.n_pairs_method.to_numpy(float), c.n_pairs_all.to_numpy(float)
        boot = 1 - nm[idx].sum(axis=1) / na[idx].sum(axis=1)
        rows.append(
            dict(
                group=g,
                fraction_excluded_pooled=1 - nm.sum() / na.sum(),
                bootstrap_se=boot.std(ddof=1),
                ci_low=np.percentile(boot, 2.5),
                ci_high=np.percentile(boot, 97.5),
                pairs_called=int(nm.sum()),
                pairs_all=int(na.sum()),
                n_types=len(types),
            )
        )
    return pd.DataFrame(rows)


def specificity_sensitivity_by_type(name, folder, groups):
    """Specificity and sensitivity among the co-expressed pairs, for every method and network type.

    Input     nonedge_correlated_allpairs_<set>_oneclone.csv; pairs with Spearman p < 0.01, one cell per clone
    Output    one row per type and method:
              specificity = non-edges not called / all co-expressed non-edges
              sensitivity = true edges called / all co-expressed true edges
    Types without co-expressed true edges or without co-expressed non-edges are left out.
    """
    d = pd.read_csv(plot_dir(folder) / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d["correlated"] = d.correlated.astype(bool)
    d["edge"] = d.edge.astype(bool)
    d["type"] = d.network.str.replace(r"_network\d+$", "", regex=True) if name == "synthetic" else d.network
    calls = {"TwINFER regulation": d.scenario.isin([2, 3]), "TwINFER top-k": d.in_topk_TwINFER.astype(bool)}
    calls.update({NAME.get(m, m) + " top-k": d[f"in_topk_{m}"].astype(bool) for m in METHODS})
    co = d.correlated
    n_ne = d[co & ~d.edge].groupby("type").size()
    n_te = d[co & d.edge].groupby("type").size()
    types = n_ne.index.intersection(n_te.index)
    rows = []
    for g in groups:
        fp = d[calls[g] & co & ~d.edge].groupby("type").size().reindex(types, fill_value=0)
        tp = d[calls[g] & co & d.edge].groupby("type").size().reindex(types, fill_value=0)
        for t in types:
            rows.append(
                dict(
                    type=t,
                    group=g,
                    specificity=1 - fp[t] / n_ne[t],
                    sensitivity=tp[t] / n_te[t],
                    coexpressed_non_edges=int(n_ne[t]),
                    coexpressed_true_edges=int(n_te[t]),
                    non_edges_called=int(fp[t]),
                    true_edges_called=int(tp[t]),
                )
            )
    return pd.DataFrame(rows)


def bars_spec_sens(ax, order, df, colour, w=0.38):
    """two bars per method in the method's colour: specificity solid (left), sensitivity hatched (right); bar = mean over the network types, error bar = SEM
    over the types."""
    plt.rcParams["hatch.linewidth"] = 0.5
    for i, g in enumerate(order):
        c = df[df.group == g]
        for k, (col, hatch) in enumerate((("specificity", None), ("sensitivity", "//////"))):
            v = c[col].to_numpy()
            x = i + (k - 0.5) * w
            ax.bar(x, v.mean(), width=w, color=colour[g.replace(" top-k", "")], hatch=hatch, edgecolor="black", linewidth=0.5)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="black", lw=0.5, capsize=0.8, capthick=0.5, zorder=3)


def label(g):
    """Axis label of a method."""
    return g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER (thresholded)").replace("SPEARMAN", "co-expression")

W = 250.0                                                # page width in pt
BRACKET_GAP_PT = 2.5  # space between the lowest bracketed label and the bracket line


def label_brackets(fig, spans):
    """'top-k' brackets placed from the drawn (rotated) labels: each spans the labels of its methods (left edge of the first to right edge of the last),
    all at one height just below the lowest bracketed label, the text centred under the line. spans: list of (axes, first tick index, last tick index)."""
    from matplotlib.lines import Line2D
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [[ax.get_xticklabels()[i].get_window_extent(r) for i in range(i0, i1 + 1)] for ax, i0, i1 in spans]
    y_px = min(b.y0 for bb in boxes for b in bb) - BRACKET_GAP_PT * fig.dpi / 72
    for bb in boxes:
        (x0, y), (x1, _) = inv.transform([(min(b.x0 for b in bb), y_px), (max(b.x1 for b in bb), y_px)])
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color="black", lw=0.4))
        fig.text((x0 + x1) / 2, y - 1.5 / H, "top-k", ha="center", va="top", fontsize=FONT, color="black")
# room for the rotated 'TwINFER (thresholded)' label (also covers the two-line y label) / nothing on the right
LEFT_MARGIN, RIGHT_MARGIN = 40.0, 3.0
RATIO = 128.0 / 96.0    # left : right panel width


def all_networks(args):
    """Draw one figure for both network sets, with the same layout as the figures per set.

    left      share of all co-expressed non-edge pairs that a method does not call (corrected_radar_weight, pooled_bootstrap), counted
              over the pairs of both sets, so the synthetic set with its larger number of pairs weighs more
    right     directed precision (directed_by_type), mean and standard error over the 32 network types; grey dashed line: random calls
    Output    <final_plots>/benchmarks/all_networks_nonedge_correlated/all_networks_nonedge_and_direction_250pt_45deg.pdf and the plotted values (all_networks_*.csv)
    """
    avail = W - LEFT_MARGIN - RIGHT_MARGIN - args.gap_pt
    w1 = avail * RATIO / (1 + RATIO)
    w2 = avail - w1
    order_left, order_right, colour = radar_style()
    order_left = ["TwINFER regulation", "TwINFER top-k"] + [f"{key(m)} top-k" for m in radar.GRADE[::-1]]
    colour["SPEARMAN"] = radar.COLOR["SPEARMAN"]
    out = ROOT / "final_plots" / "benchmarks" / "all_networks_nonedge_correlated"
    out.mkdir(parents=True, exist_ok=True)
    corr, dirs, rnds = [], [], []
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        c = corrected_radar_weight(name, folder, order_left)
        c["type"] = name + ": " + c.type
        corr.append(c)
        d, rnd = directed_by_type(name, folder, order_right)
        d["type"] = name + ": " + d.type
        dirs.append(d)
        rnds.append((rnd, d.type.nunique()))
    corr, dirdf = pd.concat(corr, ignore_index=True), pd.concat(dirs, ignore_index=True)
    rnd_all = sum(r * n for r, n in rnds) / sum(n for _, n in rnds)
    corr.to_csv(out / "all_networks_fraction_corrected_by_type.csv", index=False)
    dirdf.to_csv(out / "all_networks_directed_precision_by_type.csv", index=False)
    pooled = pooled_bootstrap(corr, order_left)
    pooled.to_csv(out / "all_networks_fraction_excluded_pooled_bootstrap.csv", index=False)
    fig = plt.figure(figsize=(W / 72, H / 72))
    a1 = fig.add_axes([LEFT_MARGIN / W, BOTTOM / H, w1 / W, HEIGHT / H])
    a2 = fig.add_axes([(LEFT_MARGIN + w1 + args.gap_pt) / W, BOTTOM / H, w2 / W, HEIGHT / H])
    for i, g in enumerate(order_left):
        r = pooled[pooled.group == g].iloc[0]
        a1.bar(i, r.fraction_excluded_pooled, width=0.7, color=colour[g.replace(" top-k", "")])
        a1.errorbar(i, r.fraction_excluded_pooled, yerr=r.bootstrap_se, color="black", lw=0.5, capsize=1.2, capthick=0.5, zorder=3)
    rotated(a1, [label(g) for g in order_left])
    a1.set_ylabel("co-expressed non-edge\npairs fixed", fontsize=FONT, color="black", labelpad=1.5)
    bars_sem(a2, order_right, dirdf, "precision", colour)
    rotated(a2, order_right)
    a2.set_ylabel("directed precision", fontsize=FONT, color="black", labelpad=1.5)
    a2.axhline(rnd_all, xmin=0, xmax=1, color=radar.RANDOM_COLOR, ls=radar.RANDOM_LS, lw=0.5, zorder=4)
    for ax in (a1, a2):
        finish(ax)
    label_brackets(fig, [(a1, 1, len(order_left) - 1), (a2, 0, len(order_right) - 1)])
    for a in fig.findobj():
        if hasattr(a, "set_clip_on"):
            a.set_clip_on(False)
    fig.savefig(out / "all_networks_nonedge_and_direction_250pt_45deg.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print("all networks ok", pooled.round(3).to_string(), dirdf.groupby("group").precision.mean().round(3).to_string(), "random", round(rnd_all, 3))


def main():
    """Draw the figure of each network set, or the figure of all networks with --all_networks."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gap_pt", type=float, default=21.0, help="space between the panels (pt): the right panel's tick numbers and y label")
    parser.add_argument(
        "--all_networks",
        action="store_true",
        help="one figure for both sets: left = share of the co-expressed non-edge pairs not called (all pairs of both sets), "
        "right = directed precision (mean over the 32 network types)",
    )
    parser.add_argument("--sets", nargs="+", default=["synthetic", "real"], choices=["synthetic", "real"])
    parser.add_argument(
        "--synthetic_plot_data",
        default=None,
        help="default <final_figure_data>/benchmarks/synthetic_network/plot_data (also used for the colour order of the radar style)",
    )
    parser.add_argument("--synthetic_output", default=None, help="PDF folder, default <final_plots>/benchmarks/synthetic_network/nonedge_correlated")
    args = parser.parse_args()
    if args.synthetic_plot_data:
        PLOT_DATA["synthetic_network"] = Path(args.synthetic_plot_data)
    if args.synthetic_output:
        OUTPUT["synthetic_network"] = Path(args.synthetic_output)
    if args.all_networks:
        return all_networks(args)
    avail = W - LEFT_MARGIN - RIGHT_MARGIN - args.gap_pt
    w1 = avail * RATIO / (1 + RATIO)
    w2 = avail - w1
    order_left, order_right, colour = radar_style()
    # radar order strongest -> weakest, Spearman included
    order_left = ["TwINFER regulation", "TwINFER top-k"] + [f"{key(m)} top-k" for m in radar.GRADE[::-1]]
    colour["SPEARMAN"] = radar.COLOR["SPEARMAN"]
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        if name not in args.sets:
            continue
        plot_data = plot_dir(folder)
        out = OUTPUT.get(folder, ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated")
        out.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(W / 72, H / 72))
        a1 = fig.add_axes([LEFT_MARGIN / W, BOTTOM / H, w1 / W, HEIGHT / H])
        a2 = fig.add_axes([(LEFT_MARGIN + w1 + args.gap_pt) / W, BOTTOM / H, w2 / W, HEIGHT / H])
        corr = corrected_radar_weight(name, folder, order_left)
        corr.to_csv(plot_data / f"{name}_fraction_corrected_radar_weight_250pt_45deg.csv", index=False)
        ss = specificity_sensitivity_by_type(name, folder, order_left)
        ss.to_csv(plot_data / f"{name}_specificity_sensitivity_coexpressed_by_type_250pt_45deg.csv", index=False)
        bars_spec_sens(a1, order_left, ss, colour)      # bar = mean over the network types (radar weighting), error bar = SEM over the types
        from matplotlib.patches import Patch

        a1.legend(
            handles=[
                Patch(facecolor="#777777", edgecolor="black", linewidth=0.5, label="co-expressed non-edges fixed (specificity)"),
                Patch(facecolor="#777777", edgecolor="black", linewidth=0.5, hatch="//////", label="co-expressed true edges kept (sensitivity)"),
            ],
            frameon=False,
            fontsize=FONT,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.0),
            handlelength=0.9,
            handleheight=0.8,
            borderpad=0,
            labelspacing=0.2,
        )
        rotated(a1, [label(g) for g in order_left])
        a1.set_ylabel("fraction within\ncorrelated pairs", fontsize=FONT, color="black", labelpad=1.5)
        dirdf, rnd_radar = directed_by_type(name, folder, order_right)
        dirdf.to_csv(plot_data / f"{name}_directed_precision_by_type_250pt_45deg.csv", index=False)
        bars_sem(a2, order_right, dirdf, "precision", colour)
        rotated(a2, order_right)
        a2.set_ylabel("directed precision", fontsize=FONT, color="black", labelpad=1.5)
        a2.axhline(rnd_radar, xmin=0, xmax=1, color=radar.RANDOM_COLOR, ls=radar.RANDOM_LS, lw=0.5, zorder=4)    # random ranking
        for ax in (a1, a2):
            finish(ax)
        for ax in (a1, a2):  # room above 1.0 for the two-row legend of the left panel; both panels get the same scale, the y axis line stops at 1.0
            ax.set_ylim(0, 1.3)
            ax.spines["left"].set_bounds(0, 1.0)
            ax.yaxis.label.set_y(0.5 / 1.3)      # y label centred on the 0-1 axis line, below the legend
        # types where a method calls MORE co-expression false positives than Spearman are negative: axis extended below 0
        lo = min(0.0, np.floor(corr.fraction_corrected.min() / 0.2) * 0.2)
        if lo < 0:
            a1.set_ylim(lo - 0.05, 1.05)
            a1.set_yticks(np.round(np.arange(lo, 1.01, 0.2), 1))
            a1.axhline(0, color="black", lw=0.4, zorder=1)
        label_brackets(fig, [(a1, 1, len(order_left) - 1), (a2, 0, len(order_right) - 1)])      # left: every method after TwINFER regulation; right: all four
        for a in fig.findobj():                                                       # no clipping masks, so the PDF is easy to edit
            if hasattr(a, "set_clip_on"):
                a.set_clip_on(False)
        fig.savefig(out / f"{name}_nonedge_and_direction_250pt_45deg.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        plt.close(fig)
        print(name, "ok", f"panels {w1:.1f} + {w2:.1f} pt, gap {args.gap_pt:.0f} pt")


# %% Main
if __name__ == "__main__":
    main()
