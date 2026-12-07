"""plot_nonedge_and_direction_300pt_45deg.py at 250 pt total width, with the gap between the two panels as small as the right panel's y axis allows
(same data, bars, colours, dots, x labels at 45 degrees, every text 6 pt, no legend; 2 PDFs, synthetic and real).
  left   fraction of the co-expression false-positive pairs (correlated non-edge pairs of the SPEARMAN top-k) that each call corrects
  right  [2026-11-22 replaced: three bars per method (correct direction / both directions / true negatives, fractions of the TRUE pairs of each type)]
         directed precision of the top-k calls of TwINFER, GENIE3, GRNBoost2 and SCODE, one bar per method: true directed edges among the called ordered pairs / called ordered pairs
         (a call X -> Y is wrong when X -> Y is not an edge: the reverse of a true edge, or no edge at all; true negatives do not enter). k = number of true directed edges, so here precision = recall at k.
Bars = mean over the 10 replicate sets, dots = each replicate set. [2026-11-22] Bar order and colours as in the radar plots (TwINFER orange, competitors strongest -> weakest on the radar gradient); 'TwINFER regulation' labelled 'TwINFER (thresholded)'. Page exactly 250 x 150 pt. Illustrator-editable: Arial, fonttype 42, no clips, transparent.
Inputs  : <plot_data>/<set>_nonedge_correlated_counts_by_replicate.csv and <set>_nonedge_correlated_directed_precision_recall_by_replicate.csv (plot_nonedge_correlated_directed.py; same top-k calls as <set>_directed_errors_by_pair_type.csv)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_and_direction_250pt_45deg.pdf ; plot data of the right panel <plot_data>/<set>_direction_precision_250pt_45deg.csv (one row per replicate set and method; random_precision = expected precision of random calls, drawn as the grey dashed line [2026-11-22])
Usage   : source env.sh; python plot_nonedge_and_direction_250pt_45deg.py [--png_check DIR] [--gap_pt 21]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np      # [2026-11-25] for the axis limit below 0
import pandas as pd

# from paper_analysis.benchmarks.plot_nonedge_and_direction_230pt import GREY, ORDER_LEFT, ORDER_RIGHT, RIGHT      # also registers Arial / fonttype 42      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_and_direction_230pt import GREY, ORDER_LEFT, ORDER_RIGHT, RIGHT      # also registers Arial / fonttype 42
# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_and_direction_300pt_45deg import FONT, BOTTOM, HEIGHT, H, bracket, finish, rotated      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_and_direction_300pt_45deg import FONT, BOTTOM, HEIGHT, H, bracket, finish, rotated
# from paper_analysis.benchmarks.plot_nonedge_correlated_by_replicate import RNG      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_by_replicate import RNG
from paper_analysis.benchmarks.real_network.plot_code import plot_radar_real_networks as radar      # [2026-11-22] method order and colours of the radar plots
# from paper_analysis.benchmarks.plot_nonedge_correlated_directed import runs      # [2026-11-22] ground truth per network, for the random directed precision      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_directed import runs      # [2026-11-22] ground truth per network, for the random directed precision


def random_precision(name):
    """[2026-11-22] expected directed precision of k random ordered-pair calls per network, pooled over the networks of a replicate set as the bars are:
    sum_net k^2 / (n (n - 1)) / sum_net k  (k = true directed edges = calls, n = genes, self-loops excluded). One value per replicate set (rep)."""
    d = pd.DataFrame([dict(rep=key[2], k=len(edges), hit=len(edges) ** 2 / (len(genes) * (len(genes) - 1))) for key, _, _, genes, edges in runs(name)])
    g = d.groupby("rep")[["k", "hit"]].sum()
    return g.hit / g.k


def key(m):
    """[2026-11-25] group key of a method = radar label, except SPEARMAN which keeps its key (radar.LABEL now shows it as 'co-expression'; the calls / counts files use 'SPEARMAN top-k')."""
    return m if m == "SPEARMAN" else radar.LABEL.get(m, m)


def radar_style():
    """[2026-11-22] bar order and colours as in the radar plots: TwINFER (orange) first, then the competitors strongest -> weakest on the radar's gradient
    (load_mean_metrics_style of plot_radar_real_networks.py); TwINFER (thresholded) = 'TwINFER regulation', same orange as TwINFER."""
    radar.load_mean_metrics_style()
    competitors = [m for m in radar.GRADE[::-1] if m != "SPEARMAN"]
    colour = {"TwINFER regulation": radar.COLOR["TwINFER"], "TwINFER": radar.COLOR["TwINFER"]}
    colour.update({key(m): radar.COLOR[m] for m in competitors})
    left = ["TwINFER regulation", "TwINFER top-k"] + [f"{key(m)} top-k" for m in competitors]
    right = ["TwINFER"] + [key(m) for m in competitors if key(m) in ORDER_RIGHT]
    return left, right, colour


PLOT_DATA = {}      # [2026-12-03] folder -> plot_data folder overriding <final_figure_data>/benchmarks/<folder>/plot_data (--synthetic_plot_data, 12k-clone set)
OUTPUT = {}         # [2026-12-03] folder -> PDF folder overriding <final_plots>/benchmarks/<folder>/nonedge_correlated (--synthetic_output)


def plot_dir(folder):
    return PLOT_DATA.get(folder, FIGURE / folder / "plot_data")


def corrected_radar_weight(name, folder, groups):
    """[2026-11-25] fraction of the co-expression false-positive pairs corrected, with the weighting of the radar plots: per replicate set and network type
    (synthetic: network name without _repN = 25 types; real: the 7 networks) 1 - n_method / n_Spearman, n = called pairs that are correlated (Spearman p < 0.01, one cell per clone) non-edges, summed over the networks of the type;
    types with n_Spearman = 0 skipped; mean over the types with equal weight = [2026-11-25 final] one value per network type (dot) = 1 - n_method / n_all, n_all = ALL co-expressed non-edge pairs of the type (every run; independent of any method), n_method = those called by the method, both summed over the networks and the 10 replicates of the type; bar = mean over the types (equal weight), as the radar. Always 0 to 1.
    Input nonedge_correlated_allpairs_<set>_oneclone.csv (same calls as the counts file of the pooled version)."""
    # from paper_analysis.benchmarks.plot_nonedge_correlated_paths import METHODS, NAME      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
    from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import METHODS, NAME
    # d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")      [2026-12-03 replaced: plot_dir(folder)]
    d = pd.read_csv(plot_dir(folder) / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d["cn"] = d.correlated.astype(bool) & ~d.edge.astype(bool)
    d["type"] = d.network.str.replace(r"_rep\d+$", "", regex=True) if name == "synthetic" else d.network
    calls = {"TwINFER regulation": d.scenario.isin([2, 3]), "TwINFER top-k": d.in_topk_TwINFER.astype(bool), "SPEARMAN top-k": d.in_topk_SPEARMAN.astype(bool)}
    calls.update({NAME.get(m, m) + " top-k": d[f"in_topk_{m}"].astype(bool) for m in METHODS})
    # n = {g: d[m].groupby(["rep", "type"]).cn.sum() for g, m in calls.items()}      [2026-11-25 replaced: one value per replicate set (dots); now one value per network type (dots), replicates pooled within the type]
    # n_sp = n["SPEARMAN top-k"]
    # rows = []
    # for g in groups:
    #     nm = n[g].reindex(n_sp.index, fill_value=0)
    #     ok = n_sp > 0
    #     frac = 1 - nm[ok] / n_sp[ok]
    #     for rep, v in frac.groupby("rep"):
    #         rows.append(dict(rep=rep, group=g, fraction_corrected=v.mean(), n_types=len(v), n_pairs_method=int(nm[ok][rep].sum()), n_pairs_spearman=int(n_sp[ok][rep].sum())))
    # [2026-11-25 replaced: reference = Spearman's top-k (negative values possible); now the reference = ALL co-expressed non-edges of the type]
    #     n = {g: d[m].groupby("type").cn.sum() for g, m in calls.items()}      # summed over the networks and the 10 replicates of the type
    #     n_sp = n["SPEARMAN top-k"]
    #     rows = []
    #     for g in groups:
    #         nm = n[g].reindex(n_sp.index, fill_value=0)
    #         ok = n_sp > 0
    #         for typ in n_sp.index[ok]:
    #             rows.append(dict(type=typ, group=g, fraction_corrected=1 - nm[typ] / n_sp[typ], n_pairs_method=int(nm[typ]), n_pairs_spearman=int(n_sp[typ])))
    n = {g: d[m].groupby("type").cn.sum() for g, m in calls.items()}      # co-expressed non-edges called, summed over the networks and the 10 replicates of the type
    n_all = d[d.cn].groupby("type").size()                               # all co-expressed non-edge pairs of the type (every run), independent of any method
    rows = []
    for g in groups:
        nm = n[g].reindex(n_all.index, fill_value=0)
        for typ in n_all.index:
            rows.append(dict(type=typ, group=g, fraction_corrected=1 - nm[typ] / n_all[typ], n_pairs_method=int(nm[typ]), n_pairs_all=int(n_all[typ])))
    return pd.DataFrame(rows)


def precision_by_type(name, folder, groups):
    """[2026-11-25] total precision and precision within the co-expressed pairs per network type (radar weighting): per run (network x replicate) the precision of the calls
    (true edges / pairs called) and of the called pairs that are co-expressed (Spearman p < 0.01, one cell per clone; a run with no co-expressed call is skipped for the second),
    mean over the runs of a network type (synthetic: network name without _repN; real: the network). Unfiltered precision = the radar's top-k F1 (k = true edges)."""
    # from paper_analysis.benchmarks.plot_nonedge_correlated_paths import METHODS, NAME      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
    from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import METHODS, NAME
    # d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")      [2026-12-03 replaced: plot_dir(folder)]
    d = pd.read_csv(plot_dir(folder) / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d["correlated"] = d.correlated.astype(bool)
    d["edge"] = d.edge.astype(bool)
    d["type"] = d.network.str.replace(r"_rep\d+$", "", regex=True) if name == "synthetic" else d.network
    calls = {"TwINFER regulation": d.scenario.isin([2, 3]), "TwINFER top-k": d.in_topk_TwINFER.astype(bool)}
    calls.update({NAME.get(m, m) + " top-k": d[f"in_topk_{m}"].astype(bool) for m in METHODS})
    rows = []
    for g in groups:
        for (typ, net, rep), r in d[calls[g]].groupby(["type", "network", "rep"]):
            c = r[r.correlated]
            rows.append(dict(type=typ, group=g, precision=r.edge.mean(), precision_coexpressed=c.edge.mean() if len(c) else np.nan))
    return pd.DataFrame(rows).groupby(["group", "type"], as_index=False).mean()


def bars_sem(ax, order, df, col, colour):
    """one bar per method = mean over the network types, error bar = standard error of the mean over the types (types with no value skipped)."""
    for i, g in enumerate(order):
        v = df[df.group == g][col].dropna().to_numpy()
        # ax.bar(i, v.mean(), width=0.7, color=colour[g.replace(" top-k", "")])      [2026-11-25 replaced: no outline; now black outline]
        ax.bar(i, v.mean(), width=0.7, color=colour[g.replace(" top-k", "")], edgecolor="black", linewidth=0.5)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="black", lw=0.5, capsize=1.2, capthick=0.5, zorder=3)


def directed_by_type(name, folder, order_right):
    """[2026-11-25] directed top-k precision per network type, the values of the directed unsigned radar axis (summary_directed_by_type.csv / summary_directed_by_network.csv, compute_metrics*.py;
    k = true directed edges, so precision = recall = the radar's top-k F1 for these methods; mean over the runs of the type); and the radar's random-predictor level for that axis
    (row Random of <set>_radar_metric_means_topk_f1.csv, base rate averaged over the types like the metrics)."""
    # plot_data = FIGURE / folder / "plot_data"      [2026-12-03 replaced: plot_dir(folder)]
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
    """[2026-11-25] fraction of ALL co-expressed non-edge pairs of the benchmark set that a method does not call, pooled over every network and replicate:
    1 - sum(n_method) / sum(n_all) (what gets fixed vs not fixed, counted in pairs). Error = standard error from a bootstrap over the network types
    (types resampled with replacement, n_boot draws, the same draws for every method; the types are the 25 synthetic types / 7 real networks); ci = 2.5 / 97.5 percentiles."""
    rng = np.random.RandomState(seed)
    types = sorted(corr.type.unique())
    idx = rng.randint(0, len(types), size=(n_boot, len(types)))
    rows = []
    for g in groups:
        c = corr[corr.group == g].set_index("type").reindex(types)
        nm, na = c.n_pairs_method.to_numpy(float), c.n_pairs_all.to_numpy(float)
        boot = 1 - nm[idx].sum(axis=1) / na[idx].sum(axis=1)
        rows.append(dict(group=g, fraction_excluded_pooled=1 - nm.sum() / na.sum(), bootstrap_se=boot.std(ddof=1), ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                         pairs_called=int(nm.sum()), pairs_all=int(na.sum()), n_types=len(types)))
    return pd.DataFrame(rows)


def balanced_accuracy_bootstrap(name, folder, groups, n_boot=2000, seed=0):
    """[2026-11-25] balanced accuracy of a method's calls within the co-expression world, pooled over every network and replicate of the set:
    every co-expressed pair (Spearman p < 0.01, one cell per clone; true edge or non-edge) is either called or not called by the method;
      specificity = co-expressed NON-edges not called / all co-expressed non-edges   (false co-expression pairs fixed)
      sensitivity = co-expressed TRUE edges called / all co-expressed true edges    (true edges kept)
      balanced accuracy = (specificity + sensitivity) / 2   (0.5 = random calls).
    Error = standard error from a bootstrap over the network types (types resampled with replacement, n_boot draws, the same draws for every method); ci = 2.5 / 97.5 percentiles.
    Input nonedge_correlated_allpairs_<set>_oneclone.csv (same calls as the other panels)."""
    # from paper_analysis.benchmarks.plot_nonedge_correlated_paths import METHODS, NAME      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
    from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import METHODS, NAME
    # d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")      [2026-12-03 replaced: plot_dir(folder)]
    d = pd.read_csv(plot_dir(folder) / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d["correlated"] = d.correlated.astype(bool)
    d["edge"] = d.edge.astype(bool)
    d["type"] = d.network.str.replace(r"_rep\d+$", "", regex=True) if name == "synthetic" else d.network
    c = d[d.correlated]
    calls = {"TwINFER regulation": c.scenario.isin([2, 3]), "TwINFER top-k": c.in_topk_TwINFER.astype(bool)}
    calls.update({NAME.get(m, m) + " top-k": c[f"in_topk_{m}"].astype(bool) for m in METHODS})
    types = sorted(c.type.unique())
    n_e = c[c.edge].groupby("type").size().reindex(types, fill_value=0).to_numpy(float)        # co-expressed true edges per type
    n_n = c[~c.edge].groupby("type").size().reindex(types, fill_value=0).to_numpy(float)       # co-expressed non-edges per type
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(types), size=(n_boot, len(types)))
    rows = []
    for g in groups:
        m = calls[g]
        tp = c[m & c.edge].groupby("type").size().reindex(types, fill_value=0).to_numpy(float)       # co-expressed true edges called
        fp = c[m & ~c.edge].groupby("type").size().reindex(types, fill_value=0).to_numpy(float)      # co-expressed non-edges called
        f = lambda i: ((tp[i].sum() / n_e[i].sum()) + (1 - fp[i].sum() / n_n[i].sum())) / 2
        full = np.arange(len(types))
        boot = np.array([f(i) for i in idx])
        sens_b = np.array([tp[i].sum() / n_e[i].sum() for i in idx])          # [2026-11-25] separate bootstrap of the two terms (fixed / kept bars)
        spec_b = np.array([1 - fp[i].sum() / n_n[i].sum() for i in idx])
        rows.append(dict(group=g, balanced_accuracy=f(full), bootstrap_se=boot.std(ddof=1), ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                         specificity=1 - fp.sum() / n_n.sum(), specificity_se=spec_b.std(ddof=1), sensitivity=tp.sum() / n_e.sum(), sensitivity_se=sens_b.std(ddof=1), coexpressed_true_edges=int(n_e.sum()), coexpressed_non_edges=int(n_n.sum()),
                         true_edges_called=int(tp.sum()), non_edges_called=int(fp.sum()), n_types=len(types)))
    return pd.DataFrame(rows)


def specificity_sensitivity_by_type(name, folder, groups):
    """[2026-11-25] within the co-expressed pairs (Spearman p < 0.01, one cell per clone; true edge or non-edge), per network type (synthetic: network name without _repN; real: the network; runs pooled):
      specificity = co-expressed NON-edges not called / all co-expressed non-edges   (false co-expression pairs fixed)
      sensitivity = co-expressed TRUE edges called / all co-expressed true edges    (true edges kept)
    TwINFER top-k = |z_rho_Delta| (the radar's undirected axis); calls as in the other panels (top-k, k = true edges, ties kept; TwINFER (thresholded) = scenario 2 or 3).
    Types without co-expressed true edges (or non-edges) are skipped. Input nonedge_correlated_allpairs_<set>_oneclone.csv."""
    # from paper_analysis.benchmarks.plot_nonedge_correlated_paths import METHODS, NAME      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
    from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import METHODS, NAME
    # d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")      [2026-12-03 replaced: plot_dir(folder)]
    d = pd.read_csv(plot_dir(folder) / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d["correlated"] = d.correlated.astype(bool)
    d["edge"] = d.edge.astype(bool)
    d["type"] = d.network.str.replace(r"_rep\d+$", "", regex=True) if name == "synthetic" else d.network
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
            rows.append(dict(type=t, group=g, specificity=1 - fp[t] / n_ne[t], sensitivity=tp[t] / n_te[t], coexpressed_non_edges=int(n_ne[t]), coexpressed_true_edges=int(n_te[t]),
                             non_edges_called=int(fp[t]), true_edges_called=int(tp[t])))
    return pd.DataFrame(rows)


def bars_spec_sens(ax, order, df, colour, w=0.38):
    """[2026-11-25] two bars per method in the method's colour: specificity solid (left), sensitivity hatched (right); bar = mean over the network types, error bar = SEM over the types."""
    plt.rcParams["hatch.linewidth"] = 0.5
    for i, g in enumerate(order):
        c = df[df.group == g]
        for k, (col, hatch) in enumerate((("specificity", None), ("sensitivity", "//////"))):
            v = c[col].to_numpy()
            x = i + (k - 0.5) * w
            # ax.bar(x, v.mean(), width=w, color=colour[g.replace(" top-k", "")], hatch=hatch, edgecolor="white", linewidth=0)      [2026-11-25 replaced: white hatch, no outline; now black hatch and black outline]
            ax.bar(x, v.mean(), width=w, color=colour[g.replace(" top-k", "")], hatch=hatch, edgecolor="black", linewidth=0.5)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="black", lw=0.5, capsize=0.8, capthick=0.5, zorder=3)


def label(g):
    """x label: method name without ' top-k'; [2026-11-22] 'TwINFER regulation' shown as 'TwINFER (thresholded)'."""
    # return g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER (thresholded)")      # one line; LEFT_MARGIN widened so it stays on the page      [2026-11-25 replaced]
    return g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER (thresholded)").replace("SPEARMAN", "co-expression")      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot

W = 250.0                                                # page width in pt
BRACKET_GAP_PT = 2.5                                     # [2026-11-16] space between the lowest bracketed label and the bracket line


def label_brackets(fig, spans):
    """[2026-11-16] 'top-k' brackets placed from the drawn (rotated) labels: each spans the labels of its methods (left edge of the first to right edge of the last),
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
# LEFT_MARGIN, RIGHT_MARGIN = 34.0, 3.0                    # room for the left two-line y label / nothing on the right      [2026-11-22 replaced: 'TwINFER (thresholded)' label is longer]
LEFT_MARGIN, RIGHT_MARGIN = 40.0, 3.0                    # room for the rotated 'TwINFER (thresholded)' label (also covers the two-line y label) / nothing on the right
RATIO = 128.0 / 96.0                                     # left : right panel width, as in the 300 pt version


def merged(args):
    """[2026-11-25] synthetic + real merged into one figure (same layout as the per-set figures).
    left : fraction of ALL co-expressed non-edge pairs not called (corrected_radar_weight of each set, types prefixed with the set, pooled_bootstrap over the 25 synthetic types + 7 real networks);
           TwINFER top-k = |z_rho_Delta|; pooled over every pair, so the synthetic set (more pairs) weighs more.
    right: directed precision of the radar's directed axis (directed_by_type of each set), mean over all 32 types (equal weight per type), error bar = SEM over the types; grey dashed = radar random level, averaged over the same types.
    Outputs: final_plots/benchmarks/merged_nonedge_correlated/merged_nonedge_and_direction_250pt_45deg.pdf ; plot data beside it (merged_*.csv)."""
    avail = W - LEFT_MARGIN - RIGHT_MARGIN - args.gap_pt
    w1 = avail * RATIO / (1 + RATIO)
    w2 = avail - w1
    order_left, order_right, colour = radar_style()
    order_left = ["TwINFER regulation", "TwINFER top-k"] + [f"{key(m)} top-k" for m in radar.GRADE[::-1]]
    colour["SPEARMAN"] = radar.COLOR["SPEARMAN"]
    out = ROOT / "final_plots" / "benchmarks" / "merged_nonedge_correlated"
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
    corr.to_csv(out / "merged_fraction_corrected_by_type.csv", index=False)
    dirdf.to_csv(out / "merged_directed_precision_by_type.csv", index=False)
    pooled = pooled_bootstrap(corr, order_left)
    pooled.to_csv(out / "merged_fraction_excluded_pooled_bootstrap.csv", index=False)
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
    fig.savefig(out / "merged_nonedge_and_direction_250pt_45deg.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.png_check:
        fig.savefig(Path(args.png_check) / "merged_nonedge_and_direction_250pt_45deg.png", dpi=400, facecolor="white")
    plt.close(fig)
    print("merged ok", pooled.round(3).to_string(), dirdf.groupby("group").precision.mean().round(3).to_string(), "random", round(rnd_all, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--png_check", default=None, help="optional folder for a png per set (for looking only)")
    parser.add_argument("--gap_pt", type=float, default=21.0, help="space between the panels (pt): the right panel's tick numbers and y label")
    parser.add_argument("--merged", action="store_true", help="[2026-11-25] ONE figure with synthetic and real merged: left = co-expressed non-edge pairs fixed (pooled over all pairs of both sets, bootstrap over the 25 + 7 types), right = directed precision (mean over the 32 types, SEM)")
    parser.add_argument("--four_panel", action="store_true", help="also write the 4-panel version (not used: the figure has 2 panels)")
    # [2026-12-03 added] 12k-clone synthetic set: other plot_data / PDF folder, and the choice of sets (default both, as before)
    parser.add_argument("--sets", nargs="+", default=["synthetic", "real"], choices=["synthetic", "real"])
    parser.add_argument("--synthetic_plot_data", default=None, help="default <final_figure_data>/benchmarks/synthetic_network/plot_data (also used for the colour order of the radar style)")
    parser.add_argument("--synthetic_output", default=None, help="PDF folder, default <final_plots>/benchmarks/synthetic_network/nonedge_correlated")
    args = parser.parse_args()
    if args.synthetic_plot_data:
        PLOT_DATA["synthetic_network"] = Path(args.synthetic_plot_data)
        radar.MEAN_METRICS_PLOT_DATA["synthetic_network"] = Path(args.synthetic_plot_data)      # colours / order from the same (12k) mean metrics
    if args.synthetic_output:
        OUTPUT["synthetic_network"] = Path(args.synthetic_output)
    if args.merged:
        return merged(args)
    avail = W - LEFT_MARGIN - RIGHT_MARGIN - args.gap_pt
    w1 = avail * RATIO / (1 + RATIO)
    w2 = avail - w1
    order_left, order_right, colour = radar_style()      # [2026-11-22] radar order and colours (was ORDER_LEFT / ORDER_RIGHT, all bars GREY)
    # order_left = order_left[:1] + ["SPEARMAN top-k"] + order_left[1:]      [2026-11-25 replaced: Spearman right after TwINFER (thresholded); now at its place in the radar legend order]
    order_left = ["TwINFER regulation", "TwINFER top-k"] + [f"{key(m)} top-k" for m in radar.GRADE[::-1]]      # radar order strongest -> weakest, Spearman included
    colour["SPEARMAN"] = radar.COLOR["SPEARMAN"]
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        if name not in args.sets:      # [2026-12-03]
            continue
        # plot_data = FIGURE / folder / "plot_data"      [2026-12-03 replaced: plot_dir / OUTPUT]
        # out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        plot_data = plot_dir(folder)
        out = OUTPUT.get(folder, ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated")
        out.mkdir(parents=True, exist_ok=True)
        # [2026-12-03 removed: counts / spearman_n were no longer drawn (left panel = specificity / sensitivity since 2026-11-25)]
        # counts = pd.read_csv(plot_data / f"{name}_nonedge_correlated_counts_by_replicate.csv")
        # counts = counts[counts.cls == "all"]
        # spearman_n = counts[counts.group == "SPEARMAN top-k"].set_index("rep").n
        # errors = pd.read_csv(plot_data / f"{name}_directed_errors_by_pair_type.csv")      [2026-11-22 replaced: right panel = directed precision]
        # errors["strict"] = errors["correct direction inferred"] / errors["one-sided"]
        # [2026-12-03] the pooled-by-replicate directed precision (plot data of the right panel before 2026-11-25; the panel now draws directed_by_type below) is written only where its
        # input exists (6k folders); the 12k-clone set has no two-time pair stats, and random_precision() reads the 6k folders, so it is not made there
        pr_file = plot_data / f"{name}_nonedge_correlated_directed_precision_recall_by_replicate.csv"
        if folder not in PLOT_DATA and pr_file.exists():
            pr = pd.read_csv(pr_file)
            pr = pr[pr.method.isin(order_right)].assign(_o=lambda d: d.method.map(order_right.index)).sort_values(["_o", "rep"]).drop(columns="_o")
            rnd = random_precision(name)      # [2026-11-22] random directed precision per replicate set
            pr[["rep", "method", "called", "true_edges", "reversed_of_true_edge", "precision"]].assign(
                no_edge_calls=pr.called - pr.true_edges - pr.reversed_of_true_edge, random_precision=pr.rep.map(rnd)).to_csv(plot_data / f"{name}_direction_precision_250pt_45deg.csv", index=False)
        fig = plt.figure(figsize=(W / 72, H / 72))
        a1 = fig.add_axes([LEFT_MARGIN / W, BOTTOM / H, w1 / W, HEIGHT / H])
        a2 = fig.add_axes([(LEFT_MARGIN + w1 + args.gap_pt) / W, BOTTOM / H, w2 / W, HEIGHT / H])
        # for i, g in enumerate(ORDER_LEFT):      [2026-11-22 replaced: radar order and colours, 'TwINFER (thresholded)' label]
        #     v = 1 - (counts[counts.group == g].set_index("rep").n / spearman_n).to_numpy()
        #     a1.bar(i, v.mean(), width=0.7, color=GREY)
        #     a1.scatter(i + RNG.uniform(-0.15, 0.15, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        # rotated(a1, [g.replace(" top-k", "") for g in ORDER_LEFT])
        # for i, g in enumerate(order_left):      [2026-11-25 replaced: pooled over the networks of a replicate set (large networks dominate); now the radar's weighting, corrected_radar_weight()]
        #     v = 1 - (counts[counts.group == g].set_index("rep").n / spearman_n).to_numpy()
        #     a1.bar(i, v.mean(), width=0.7, color=colour[g.replace(" top-k", "")])
        #     a1.scatter(i + RNG.uniform(-0.15, 0.15, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        corr = corrected_radar_weight(name, folder, order_left)
        corr.to_csv(plot_data / f"{name}_fraction_corrected_radar_weight_250pt_45deg.csv", index=False)
        # for i, g in enumerate(order_left):      [2026-11-25 replaced: mean over the network types with SEM; now pooled over all pairs with a bootstrap error bar]
        #     v = corr[corr.group == g].sort_values("type").fraction_corrected.to_numpy()      # one value per network type
        #     a1.bar(i, v.mean(), width=0.7, color=colour[g.replace(" top-k", "")])
        #     a1.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="black", lw=0.5, capsize=1.2, capthick=0.5, zorder=3)
        # pooled = pooled_bootstrap(corr, order_left)      [2026-11-25 replaced: fraction of co-expressed non-edges not called only (rewards calling elsewhere); now balanced accuracy within the co-expression world]
        # pooled.to_csv(plot_data / f"{name}_fraction_excluded_pooled_bootstrap_250pt_45deg.csv", index=False)
        # for i, g in enumerate(order_left):
        #     r = pooled[pooled.group == g].iloc[0]
        #     a1.bar(i, r.fraction_excluded_pooled, width=0.7, color=colour[g.replace(" top-k", "")])
        #     a1.errorbar(i, r.fraction_excluded_pooled, yerr=r.bootstrap_se, color="black", lw=0.5, capsize=1.2, capthick=0.5, zorder=3)
        # [2026-11-25 replaced: fixed / kept two-bar panel; now one bar per method = precision within the co-expressed pairs (per network type, SEM over types), as the directed panel]
        # ba = balanced_accuracy_bootstrap(name, folder, order_left)
        # ba.to_csv(plot_data / f"{name}_balanced_accuracy_coexpressed_bootstrap_250pt_45deg.csv", index=False)
        # [2026-11-25 replaced: one balanced-accuracy bar (does not show the correction); now two bars: false pairs fixed | true edges kept]
        # for i, g in enumerate(order_left):
        #     r = ba[ba.group == g].iloc[0]
        #     a1.bar(i, r.balanced_accuracy, width=0.7, color=colour[g.replace(" top-k", "")])
        #     a1.errorbar(i, r.balanced_accuracy, yerr=r.bootstrap_se, color="black", lw=0.5, capsize=1.2, capthick=0.5, zorder=3)      # bootstrap SE over the network types
        # a1.axhline(0.5, xmin=0, xmax=1, color=radar.RANDOM_COLOR, ls=radar.RANDOM_LS, lw=0.5, zorder=4)      # random calls
        # from matplotlib.colors import to_rgb
        # from matplotlib.patches import Patch
        # wb = 0.38
        # for i, g in enumerate(order_left):
        #     r = ba[ba.group == g].iloc[0]
        #     col = colour[g.replace(" top-k", "")]
        #     light = tuple(0.5 + 0.5 * x for x in to_rgb(col))
        #     for k, (val, se, c) in enumerate(((r.specificity, r.specificity_se, col), (r.sensitivity, r.sensitivity_se, light))):
        #         x = i + (k - 0.5) * wb
        #         a1.bar(x, val, width=wb, color=c)
        #         a1.errorbar(x, val, yerr=se, color="black", lw=0.5, capsize=0.8, capthick=0.5, zorder=3)      # bootstrap SE over the network types
        # a1.legend(handles=[Patch(facecolor="#555555", label="co-expression false pairs fixed"), Patch(facecolor="#BBBBBB", label="true co-expressed edges kept")],
        #           frameon=False, fontsize=FONT, loc="upper right", bbox_to_anchor=(1.0, 1.12), handlelength=0.8, handleheight=0.8, borderpad=0, labelspacing=0.2)
        # prec = precision_by_type(name, folder, order_left)      [2026-11-25 replaced: precision within the co-expressed pairs; now specificity (solid) and sensitivity (hatched) within the co-expressed pairs]
        # prec.to_csv(plot_data / f"{name}_precision_within_coexpressed_by_type_250pt_45deg.csv", index=False)
        # bars_sem(a1, order_left, prec, "precision_coexpressed", colour)      # bar = mean over the network types (radar weighting), error bar = SEM over the types
        ss = specificity_sensitivity_by_type(name, folder, order_left)
        ss.to_csv(plot_data / f"{name}_specificity_sensitivity_coexpressed_by_type_250pt_45deg.csv", index=False)
        bars_spec_sens(a1, order_left, ss, colour)      # bar = mean over the network types (radar weighting), error bar = SEM over the types
        from matplotlib.patches import Patch
        # a1.legend(...ncol=2, labels "specificity" / "sensitivity")      [2026-11-25 replaced: one row with the short names; now two rows with the metric spelled out]
        a1.legend(handles=[Patch(facecolor="#777777", edgecolor="black", linewidth=0.5, label="co-expressed non-edges fixed (specificity)"), Patch(facecolor="#777777", edgecolor="black", linewidth=0.5, hatch="//////", label="co-expressed true edges kept (sensitivity)")],
                  frameon=False, fontsize=FONT, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=0.9, handleheight=0.8, borderpad=0, labelspacing=0.2)
        rotated(a1, [label(g) for g in order_left])
        # bracket(a1, 0.6, len(ORDER_LEFT) - 1 + 0.4, y=-0.62)      [2026-11-16 replaced: label_brackets below]
        # a1.set_ylabel("precision within\nco-expressed pairs", fontsize=FONT, color="black", labelpad=1.5)      [2026-11-25 replaced]
        # a1.set_ylabel("fraction within\nco-expressed pairs", fontsize=FONT, color="black", labelpad=1.5)      [2026-11-25 replaced]
        a1.set_ylabel("fraction within\ncorrelated pairs", fontsize=FONT, color="black", labelpad=1.5)
        # w = 0.27      [2026-11-22 replaced: three bars per method -> one directed-precision bar per method]
        # for k, (lab, colour, col) in enumerate(RIGHT):
        #     for mi, m in enumerate(ORDER_RIGHT):
        #         v = errors[errors.method == m][col].to_numpy()
        #         x = mi + (k - 1) * w
        #         a2.bar(x, v.mean(), width=w, color=colour)
        #         a2.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        # for mi, m in enumerate(order_right):      [2026-11-25 replaced: dots = replicate sets (pooled over the networks); now error bars over the network types, radar values]
        #     v = pr[pr.method == m].precision.to_numpy()
        #     a2.bar(mi, v.mean(), width=0.7, color=colour[m])
        #     a2.scatter(mi + RNG.uniform(-0.15, 0.15, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        dirdf, rnd_radar = directed_by_type(name, folder, order_right)
        dirdf.to_csv(plot_data / f"{name}_directed_precision_by_type_250pt_45deg.csv", index=False)
        bars_sem(a2, order_right, dirdf, "precision", colour)
        rotated(a2, order_right)
        # bracket(a2, -0.4, len(ORDER_RIGHT) - 1 + 0.4, y=-0.62)      # same height as the left bracket      [2026-11-16 replaced: label_brackets below]
        # a2.set_ylabel("fraction of edge pairs of the type", fontsize=FONT, color="black", labelpad=1.5)      [2026-11-22 replaced]
        a2.set_ylabel("directed precision", fontsize=FONT, color="black", labelpad=1.5)
        # a2.axhline(rnd.mean(), xmin=0, xmax=1, ...)      [2026-11-25 replaced: pooled random level; now the radar's random level]
        a2.axhline(rnd_radar, xmin=0, xmax=1, color=radar.RANDOM_COLOR, ls=radar.RANDOM_LS, lw=0.5, zorder=4)      # [2026-11-22] random predictor, grey dashed as in the radar plots
        for ax in (a1, a2):
            finish(ax)
        for ax in (a1, a2):      # [2026-11-25] room above 1.0 for the two-row legend of the left panel; both panels get the same scale, the y axis line stops at 1.0
            ax.set_ylim(0, 1.3)
            ax.spines["left"].set_bounds(0, 1.0)
            ax.yaxis.label.set_y(0.5 / 1.3)      # y label centred on the 0-1 axis line, below the legend
        lo = min(0.0, np.floor(corr.fraction_corrected.min() / 0.2) * 0.2)      # [2026-11-25] types where a method calls MORE co-expression false positives than Spearman are negative: axis extended below 0
        if lo < 0:
            a1.set_ylim(lo - 0.05, 1.05)
            a1.set_yticks(np.round(np.arange(lo, 1.01, 0.2), 1))
            a1.axhline(0, color="black", lw=0.4, zorder=1)
        # label_brackets(fig, [(a1, 1, len(ORDER_LEFT) - 1), (a2, 0, len(ORDER_RIGHT) - 1)])      [2026-11-22 replaced: radar order]
        label_brackets(fig, [(a1, 1, len(order_left) - 1), (a2, 0, len(order_right) - 1)])      # left: every method after TwINFER regulation; right: all four
        for a in fig.findobj():                                                       # no clips / masks (Illustrator-editable)
            if hasattr(a, "set_clip_on"):
                a.set_clip_on(False)
        fig.savefig(out / f"{name}_nonedge_and_direction_250pt_45deg.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        if args.png_check:
            fig.savefig(Path(args.png_check) / f"{name}_nonedge_and_direction_250pt_45deg.png", dpi=400, facecolor="white")
        plt.close(fig)
        print(name, "ok", f"panels {w1:.1f} + {w2:.1f} pt, gap {args.gap_pt:.0f} pt")
        if args.four_panel:      # [2026-11-25] 4-panel version (fraction excluded | total precision | precision within co-expressed pairs | directed precision), off by default: the figure has 2 panels
            # [2026-11-25] 4 panels: fraction of the co-expression false positives excluded | total precision | precision within the co-expressed pairs | directed precision
            prec = precision_by_type(name, folder, order_left)
            prec.to_csv(plot_data / f"{name}_precision_by_type_4panel.csv", index=False)
            WP, WD, GAP4 = 88.0, 66.0, 48.0                                  # the three 9-bar panels, the directed panel, the gap between panels (room for the rotated 'TwINFER (thresholded)' label and the next y label) (pt)
            W4 = LEFT_MARGIN + 3 * WP + WD + 3 * GAP4 + RIGHT_MARGIN         # page width (pt)
            x0 = LEFT_MARGIN
            fig = plt.figure(figsize=(W4 / 72, H / 72))
            axs = []
            for k, wk in enumerate((WP, WP, WP, WD)):
                axs.append(fig.add_axes([x0 / W4, BOTTOM / H, wk / W4, HEIGHT / H]))
                x0 += wk + GAP4
            b1, b2, b3, b4 = axs
            bars_sem(b1, order_left, corr, "fraction_corrected", colour)
            bars_sem(b2, order_left, prec, "precision", colour)
            bars_sem(b3, order_left, prec, "precision_coexpressed", colour)
            bars_sem(b4, order_right, dirdf, "precision", colour)      # [2026-11-25] error bars over the network types (was dots = replicate sets)
            b4.axhline(rnd_radar, xmin=0, xmax=1, color=radar.RANDOM_COLOR, ls=radar.RANDOM_LS, lw=0.5, zorder=4)
            for ax in (b1, b2, b3):
                rotated(ax, [label(g) for g in order_left])
            rotated(b4, order_right)
            b1.set_ylabel("fraction of co-expression\nfalse-positive pairs excluded", fontsize=FONT, color="black", labelpad=1.5)
            b2.set_ylabel("total precision", fontsize=FONT, color="black", labelpad=1.5)
            b3.set_ylabel("precision within\nco-expressed pairs", fontsize=FONT, color="black", labelpad=1.5)
            b4.set_ylabel("directed precision", fontsize=FONT, color="black", labelpad=1.5)
            for ax in axs:
                finish(ax)
            label_brackets(fig, [(b1, 1, len(order_left) - 1), (b2, 1, len(order_left) - 1), (b3, 1, len(order_left) - 1), (b4, 0, len(order_right) - 1)])
            for a in fig.findobj():
                if hasattr(a, "set_clip_on"):
                    a.set_clip_on(False)
            fig.savefig(out / f"{name}_nonedge_precision_and_direction_4panel_45deg.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
            if args.png_check:
                fig.savefig(Path(args.png_check) / f"{name}_nonedge_precision_and_direction_4panel_45deg.png", dpi=300, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
