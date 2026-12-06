"""The network inferred by TwINFER (directed) and by the best BEELINE method, drawn next to the ground truth, for one real-network simulation.

Three panels, same layout; no radial staggering of crowded arrowheads (terminal_depth_step=0), so every head ends on its node (a circular order of the genes with few crossing edges, twinfer.plotting.network_plots.low_crossing_circle) (drawn with the package's plot_grn, twinfer.plotting.network_plots):
  ground truth   the directed edges of the network: blue arrowhead = activation, red bar = repression; the self-loops (autoregulation) are drawn in this panel only, because neither method infers them
  TwINFER        the k highest-scoring ordered pairs of the directed score (--score directed: |rho_cross| - |rho_s|, absolute values subtracted; --score cross_time: plain |rho_cross|),
                 k = number of true directed edges (self-loops excluded); the sign of a correct edge is the sign of rho_cross in that direction (positive = arrowhead, negative = bar); wrong edges are arrowheads
  best BEELINE   the same for the BEELINE method with the highest directed AUPRC x base rate on this network (no sign: arrowheads)
Scores are averaged over the 10 simulation replicates before the top-k is taken; a pair tied with the k-th score is kept (so more than k edges can be drawn). Black solid arrow = a true edge in the
right direction, red dotted arrow = a wrong edge (not in the ground truth, or the true edge in the opposite direction), grey dashed arrow = a true edge that was not recovered (drawn with the true sign in every panel). Panel names are written above the panels (no title); the counts of found and wrong edges are printed, not drawn.

PDFs: <output>/inferred_networks/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed (inferred_networks: directed or cross_time). Default output: <project>/final_plots/benchmarks/<synthetic_network|real_network>.
Inputs  : <simulation_folder>/<network>/{GroundTruthNetwork.csv, gene_order.txt}                  (signed edges with gene_<i> names, and the gene names)
          <analysis_data>/twinfer_scores/cross_12000/<network>/<network>_rep<k>.csv                  (run_twinfer.py)
          <analysis_data>/beeline_output/cross_12000/<network>/simrep<k>/<METHOD>/rankedEdges.csv    (BEELINE, 12,000-clone cross-time runs, split 3,000 | 3,000 | 6,000)
          <plot_data>/replicates_directed.csv                                                       (to choose the best BEELINE method)
Outputs : <plot_data>/real_inferred_network_<network>[_cross_time].csv (every ordered pair: truth, scores, selected by each method), <output>/real_inferred_network_<network>[_cross_time].pdf
Usage   : source env.sh; python plot_inferred_network.py [--network HSC] [--score directed|cross_time]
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
from twinfer.plotting.network_plots import low_crossing_circle, plot_grn

# [2026-11-11 added: wider angular spread of crowded terminals and wider separation of mutual pairs (the overlap of heads / bars at a node and of the two edges of a mutual pair); terminal_depth_step stays 0 as in the header]
ACTIVATION_COLOUR, REPRESSION_COLOUR = "#2c52a0", "#d03031"          # ground-truth edges: blue arrowhead = activation, red bar = repression (as in plot_ground_truth_real.py) [2026-11-11 added]
SPACING = dict(terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"})

# BEELINE = ["GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]      [2026-11-12: SPEARMAN replaces PEARSON]
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
SIGNED_BEELINE = ["SPEARMAN", "PPCOR", "SCSGL"]      # [2026-11-15 added: methods whose weights carry a sign (as in the signed radars); their correct edges are drawn with that sign]
# LABEL = {"GRNBOOST2": "GRNBoost2"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
# CHOSEN_LABEL = {"GRNBOOST2": "GRNBoost2", "SPEARMAN": "Spearman"}      # [2026-11-19 added: panel name of a method chosen with --beeline_method]      [2026-11-25 replaced]
CHOSEN_LABEL = {"GRNBOOST2": "GRNBoost2", "SPEARMAN": "co-expression"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
# OK, WRONG, MISSED = "#111111", "#d62728", "#999999"      [2026-11-15: wrong edges #8d2c2d]
OK, WRONG, MISSED = "#111111", "#8d2c2d", "#999999"
MISSED_STYLE = (0, (4, 3))
WRONG_STYLE = ":"


# CLEAN_NAME = {"PU_1": "PU.1", "C_EBPa": "C/EBPα"}      # [2026-11-16 added] --clean_names: these two by their standard names; every other name only loses its underscores      [2026-11-16 replaced: the labels of the source figure (Singh 2005, Fig 3)]
CLEAN_NAME = {"PU_1": "PU.1", "C_EBPa": "C/EBPα", "IL_7R": "IL-7R", "GATA_1": "GATA-1", "Notch_1": "Notch-1", "PAX5": "Pax-5"}      # --clean_names: B cell names as in Singh 2005 Fig 3; any other name: "_" -> "-"
NODE_RADIUS, LABEL_FONT_SIZE, CIRCLE_RADIUS = 0.04, 5, 0.27      # node size, gene-name size (pt) and radius of the gene circle [2026-11-16 added: were fixed in draw() / the layout; options below]
EDGE_LINEWIDTH = 0.8                                   # line width of every edge in pt [2026-11-16 added: was written as 0.8 in draw(); --edge_linewidth sets it]


def draw(ax, matrix, names, label, edges=None, signs=None, pos=None):
    """The package's plot_grn. edges: [(source, target, colour, linestyle)] for an inferred network (no self-loops), drawn as arrowheads or, with signs = {(s, t): +1/-1}, as arrowhead (+1) or bar (-1);
    for the ground truth edges=None."""
    if edges is None:
        plot_grn(matrix, **SPACING, node_labels=names, ax=ax, show_colorbar=False, fixed_pos=pos, font_size=4, label_font_size=LABEL_FONT_SIZE, node_radius=NODE_RADIUS, figsize=(11, 11), edge_linewidth=EDGE_LINEWIDTH, node_edge_width=0.5, label_distance=1.2, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, terminal_depth_step=0.0, edge_colors={(i, j): ACTIVATION_COLOUR if matrix[i, j] > 0 else REPRESSION_COLOUR for i in range(len(matrix)) for j in range(len(matrix)) if matrix[i, j] != 0})
    else:
        m = np.zeros_like(matrix, dtype=float)
        for s, t, _, _ in edges:
            m[s, t] = 1.0
        plot_grn(m, **SPACING, node_labels=names, ax=ax, show_colorbar=False, fixed_pos=pos, font_size=4, label_font_size=LABEL_FONT_SIZE, node_radius=NODE_RADIUS, figsize=(11, 11), edge_linewidth=EDGE_LINEWIDTH, node_edge_width=0.5, label_distance=1.2, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, terminal_depth_step=0.0,
                 edge_colors={(s, t): c for s, t, c, _ in edges}, edge_signs=signs, edge_styles={(s, t): st for s, t, _, st in edges if st != "-"})
    ax.text(0.5, 1.03, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.0)


def top_k(scores, k):
    """Ordered pairs with a score >= the k-th highest (NaN never selected)."""
    s = scores.dropna().sort_values(ascending=False)
    return set(s.index[s >= s.iloc[k - 1]])


def spread_wrong_circle(n, true_edges, wrong_edges, weight, radius=0.27, n_restarts=12, n_steps=4000, seed=0):
    """[2026-11-15 added] Circular layout (same circle and start angle as twinfer.plotting.network_plots.low_crossing_circle) whose order has few crossings of the TRUE edges AND spreads the nodes
    that carry wrong predictions around the circle: cost = crossings + 0.01 x chord length (as low_crossing_circle) + weight x sum over pairs of such nodes of c_u c_v / (circular distance),
    c = number of wrong edges (both inferred panels, direction ignored) at the node. Simulated annealing on swaps, fixed seed."""
    chords = sorted({tuple(sorted((int(a), int(b)))) for a, b in true_edges if a != b})
    count = np.zeros(n)
    for a, b in {tuple(sorted(e)) for e in wrong_edges}:
        count[a] += 1
        count[b] += 1
    hot = [u for u in range(n) if count[u] > 0]
    wrong_pairs = sorted({tuple(sorted(e)) for e in wrong_edges})                     # [2026-11-15 added: the wrong edges themselves, direction ignored]
    rng = np.random.default_rng(seed)

    def parts(order):
        place = np.empty(n, dtype=int)
        place[order] = np.arange(n)
        crossings = 0
        for i in range(len(chords)):
            a, b = sorted((place[chords[i][0]], place[chords[i][1]]))
            for j in range(i + 1, len(chords)):
                c, d = place[chords[j][0]], place[chords[j][1]]
                if len({a, b, c, d}) == 4 and ((a < c < b) != (a < d < b)):
                    crossings += 1
        length = sum(min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) for u, v in chords)
        # crowd = sum(count[u] * count[v] / min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) for x, u in enumerate(hot) for v in hot[x + 1:])
        # [2026-11-15 replaced: most nodes carry a wrong edge, so spreading those nodes did not stop wrong edges (and the reverse arrow of a found edge) between NEIGHBOURS, whose heads pile up
        #  in the short gap; now every wrong edge pays 1 / (circular distance)^2: neighbours 1, two apart 0.25, ...; the node term stays with a small weight]
        crowd = sum(1.0 / min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) ** 2 for u, v in wrong_pairs) \
            + 0.1 * sum(count[u] * count[v] / min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) for x, u in enumerate(hot) for v in hot[x + 1:])
        return crossings, length, crowd

    def cost(order):
        crossings, length, crowd = parts(order)
        return crossings + 0.01 * length + weight * crowd

    best_order, best_cost = None, np.inf
    for _ in range(n_restarts):
        order = rng.permutation(n)
        current = cost(order)
        for step in range(n_steps):
            temperature = 1.5 * (1 - step / n_steps) + 0.02
            i, j = rng.choice(n, 2, replace=False)
            trial = order.copy()
            trial[i], trial[j] = trial[j], trial[i]
            new = cost(trial)
            if new <= current or rng.random() < np.exp((current - new) / temperature):
                order, current = trial, new
        if current < best_cost:
            best_order, best_cost = order.copy(), current
    crossings, _, crowd = parts(best_order)
    place = np.empty(n, dtype=int)
    place[best_order] = np.arange(n)
    gaps = [min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) for u, v in wrong_pairs]
    print(f"spread_wrong layout: {crossings} crossings of true edges, wrong edges between neighbours {gaps.count(1)}, two apart {gaps.count(2)} (of {len(gaps)}), crowding {crowd:.2f}")
    angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n, endpoint=False)
    return {int(node): np.array([0.5 + radius * np.cos(angles[k]), 0.5 + radius * np.sin(angles[k])]) for k, node in enumerate(best_order)}



def radar_select(scores, n, k, nonneg):
    """[2026-11-15 added] The top-k rule of compute_metrics.score_directed (the radar top-k F1) on ONE replicate: every ordered pair (unscored or NaN = 0 for BEELINE (nonneg), = lowest score - 1 for TwINFER),
    k = number of true directed edges, every pair scoring >= the k-th score is selected (ties kept), nonneg: zero scores never selected. scores: Series indexed by (source, target)."""
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    lookup = scores.groupby(level=[0, 1]).max().to_dict()
    values = [v for v in lookup.values() if np.isfinite(v)]
    floor = 0.0 if nonneg else (min(values) - 1.0 if values else -1.0)
    s = np.array([lookup.get(p, floor) for p in pairs], float)
    s = np.where(np.isnan(s), floor, s)
    kth = np.sort(s)[::-1][min(k, len(s)) - 1]
    threshold = max(s[s > 0].min() if (s > 0).any() else np.inf, kth) if nonneg else kth
    return {p for p, v in zip(pairs, s) if v >= threshold}


def f1_of(chosen, truth, k):
    tp = sum(1 for e in chosen if e in truth)
    p, r = (tp / len(chosen) if chosen else 0.0), tp / k
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="HSC")
    parser.add_argument("--spread_wrong", type=float, default=0.0, help="> 0: circular order that also spreads the nodes with wrong predictions around the circle (weight of that term; spread_wrong_circle); 0 = the low-crossing order [2026-11-15 added]")
    parser.add_argument("--score", default="directed", choices=["directed", "cross_time"], help="directed: |rho_cross| - |rho_s|;  cross_time: plain |rho_cross|")
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    parser.add_argument("--clean_names", action="store_true", help="gene names of the source figure instead of the file-safe simulation names (B cell: IL-7R, GATA-1, Pax-5, PU.1, C/EBPα, Notch-1; others: _ -> -) [2026-11-16 added]")
    parser.add_argument("--panel_gap_pt", type=float, default=0.0, help="extra space (pt) between neighbouring panels; panels keep their size, the page grows by twice this [2026-11-16 added: long gene names]")
    parser.add_argument("--side_margin_pt", type=float, default=0.0, help="extra empty margin (pt) on the left and on the right of the page; panels keep their size, the page grows by twice this [2026-11-15 added: long gene names at the page edge]")
    parser.add_argument("--best_by", default="auprc_x", choices=["auprc_x", "topk_f1"], help="metric that chooses the best BEELINE method on this network (mean over its replicates) [2026-11-15 added]")
    # parser.add_argument("--replicate", default="mean", choices=["mean", "best_f1"], help="mean: scores averaged over the replicates, then the top k; best_f1: each panel shows ONE replicate, the one with the method's best top-k F1 in replicates_directed.csv, selected with the radar top-k rule (radar_select) [2026-11-15 added]")      [2026-11-26 replaced: default mean]
    parser.add_argument("--replicate", default="best_f1", choices=["mean", "best_f1"], help="mean: scores averaged over the replicates, then the top k; best_f1: each panel shows ONE replicate, the one with the method's best top-k F1 in replicates_directed.csv, selected with the radar top-k rule (radar_select) [2026-11-15 added]")      # [2026-11-26] user: only best-replicate inferred networks are final; replicate-averaged plots archived (_archive/inferred_network_replicate_averaged_20261126)
    parser.add_argument("--edge_linewidth", type=float, default=0.8, help="line width of every edge in pt (all three panels) [2026-11-16 added]")
    parser.add_argument("--node_radius", type=float, default=0.04, help="node radius (axes units; the synthetic plot uses 0.055) [2026-11-16 added]")
    parser.add_argument("--label_font_size", type=float, default=5, help="gene-name size in pt (synthetic: 6) [2026-11-16 added]")
    parser.add_argument("--circle_radius", type=float, default=0.27, help="radius of the gene circle (axes units; synthetic: 0.36) [2026-11-16 added]")
    parser.add_argument("--beeline_method", default=None, choices=BEELINE, help="draw this BEELINE method in the third panel instead of the best one; files get the suffix _<method> (lower case) [2026-11-19 added: Spearman panels]")
    args = parser.parse_args()
    global EDGE_LINEWIDTH
    EDGE_LINEWIDTH = args.edge_linewidth
    global NODE_RADIUS, LABEL_FONT_SIZE, CIRCLE_RADIUS
    NODE_RADIUS, LABEL_FONT_SIZE, CIRCLE_RADIUS = args.node_radius, args.label_font_size, args.circle_radius
    Path(args.output).mkdir(parents=True, exist_ok=True)
    suffix = "" if args.score == "directed" else "_cross_time"
    if args.beeline_method:                                                    # [2026-11-19 added]
        suffix += f"_{args.beeline_method.lower()}"
    names =pd.read_csv(Path(args.simulation_folder) / args.network / "gene_order.txt", sep="\t").name.tolist()
    if args.clean_names:                                                       # [2026-11-16 added: gene names as written in biology (labels and plot-data csv), not the file-safe simulation names]
        # names = [CLEAN_NAME.get(g, g.replace("_", "")) for g in names]      [2026-11-16 replaced: hyphen, as in the source figure]
        names = [CLEAN_NAME.get(g, g.replace("_", "-")) for g in names]
    n = len(names)
    gt = pd.read_csv(Path(args.simulation_folder) / args.network / "GroundTruthNetwork.csv")
    matrix = np.zeros((n, n))
    for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type):
        matrix[int(a[5:]) - 1, int(b[5:]) - 1] = 1.0 if t == "+" else -1.0
    truth = {(i, j): int(matrix[i, j]) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0}
    k = len(truth)
    layout = low_crossing_circle(n, list(truth), radius=CIRCLE_RADIUS)                           # one circular order with few crossing edges, used by all three panels
    matrix_all = matrix                                                    # with the diagonal (autoregulation), drawn in the ground-truth panel only
    reps = sorted(int(re.search(r"_rep(\d+)\.csv$", f.name).group(1)) for f in (Path(args.analysis_data) / "twinfer_scores" / "cross_12000" / args.network).glob(f"{args.network}_rep*.csv"))
    tw, rho = [], []
    for r in reps:
        z = pd.read_csv(Path(args.analysis_data) / "twinfer_scores" / "cross_12000" / args.network / f"{args.network}_rep{r}.csv")
        a, b = z.gene_1.str[5:].astype(int) - 1, z.gene_2.str[5:].astype(int) - 1
        # shared = z.C.abs() if args.score == "directed" else 0.0   # [2026-11-18 renamed: C -> rho_s]
        shared = z.rho_s.abs() if args.score == "directed" else 0.0
        rho.append(pd.concat([pd.Series(z.rho_cross_12.to_numpy(), index=pd.MultiIndex.from_arrays([a, b])), pd.Series(z.rho_cross_21.to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]))
        tw.append(pd.concat([pd.Series((z.rho_cross_12.abs() - shared).to_numpy(), index=pd.MultiIndex.from_arrays([a, b])),
                             pd.Series((z.rho_cross_21.abs() - shared).to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]))
    twinfer_score = pd.concat(tw, axis=1).mean(axis=1)
    rho_cross = pd.concat(rho, axis=1).mean(axis=1)                        # signed cross-time correlation of X at 1 h with Y at 20 h, mean over the replicates
    table = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
    table = table[(table.network == args.network) & table.method.isin(BEELINE)]
    # best = table.groupby("method").auprc_x.mean().idxmax()      [2026-11-15: metric chosen by --best_by, default auprc_x as before]
    best = table.groupby("method")[args.best_by].mean().idxmax()
    if args.beeline_method:                                                    # [2026-11-19 added: a chosen BEELINE method instead of the best one]
        best = args.beeline_method
    bl = []
    bl_signed = []                                                            # [2026-11-15 added: the signed weights (the sign of a signed BEELINE method)]
    for r in reps:
        e = pd.read_csv(Path(args.analysis_data) / "beeline_output" / "cross_12000" / args.network / f"simrep{r}" / best / "rankedEdges.csv", sep="\t")
        e = e[e.Gene1 != e.Gene2]
        bl.append(pd.Series(e.EdgeWeight.abs().to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])))
        bl_signed.append(pd.Series(e.EdgeWeight.to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])))
    beeline_score = pd.concat(bl, axis=1).mean(axis=1)
    beeline_signed = pd.concat(bl_signed, axis=1).mean(axis=1)                  # [2026-11-15 added: mean signed weight over the replicates]
    picks = {"TwINFER": top_k(twinfer_score, k), best: top_k(beeline_score, k)}
    if args.replicate == "best_f1":                                           # [2026-11-15 added: same scoring as the radar, the best top-k F1 replicate of each method]
        allreps = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
        allreps = allreps[allreps.network == args.network]
        rcol = "sim_rep" if "sim_rep" in allreps.columns else "rep"
        tw_method = "TwINFER" if args.score == "directed" else "TwINFER |rho_cross|"
        chosen_rep = {}
        for method, name in ((tw_method, "TwINFER"), (best, best)):
            sub = allreps[allreps.method == method].sort_values(rcol)
            chosen_rep[name] = (int(sub.loc[sub.topk_f1.idxmax(), rcol]), float(sub.topk_f1.max()))
        twinfer_score, rho_cross = tw[reps.index(chosen_rep["TwINFER"][0])], rho[reps.index(chosen_rep["TwINFER"][0])]
        twinfer_score, rho_cross = twinfer_score.groupby(level=[0, 1]).max(), rho_cross.groupby(level=[0, 1]).max()
        beeline_score = bl[reps.index(chosen_rep[best][0])].groupby(level=[0, 1]).max()
        beeline_signed = bl_signed[reps.index(chosen_rep[best][0])]                 # [2026-11-15 added]
        picks = {"TwINFER": radar_select(twinfer_score, n, k, args.score != "directed"), best: radar_select(beeline_score, n, k, True)}
        for name in picks:
            r, f1_table = chosen_rep[name]
            f1 = f1_of(picks[name], truth, k)
            assert abs(f1 - f1_table) < 1e-9, (name, r, f1, f1_table)
            print(f"{name}: replicate {r} (best top-k F1 {f1_table:.3f}; recomputed here {f1:.3f})")
    if args.spread_wrong > 0:                                                  # [2026-11-15 added: layout from the wrong predictions of both inferred panels]
        wrong = [e for chosen in picks.values() for e in chosen if e not in truth]
        layout = spread_wrong_circle(n, list(truth), wrong, args.spread_wrong, radius=CIRCLE_RADIUS)
    # fig, axes = plt.subplots(1, 3, figsize=(230 / 72, 100 / 72))               # exactly 230 pt wide, one row; all text in real points
    # page = 230 + 2 * args.side_margin_pt                                         # [2026-11-15: 230 pt + the side margins (default 0: exactly 230 pt)]
    panel = 230 * 0.99 / 3.06                                                    # [2026-11-16: width of one panel in pt at the 230 pt layout (3 panels, wspace 0.03); kept fixed]
    page = 230 + 2 * args.side_margin_pt + 2 * args.panel_gap_pt                 # [2026-11-16: + the extra gaps between the panels (default 0: as before)]
    fig, axes = plt.subplots(1, 3, figsize=(page / 72, 100 / 72))
    draw(axes[0], matrix_all, names, "ground truth", pos=layout)
    twinfer_name = r"TwINFER $|\hat{\rho}^{\dagger}| - |\rho_{s}|$" if args.score == "directed" else r"TwINFER $|\hat{\rho}^{\dagger}|$"
    # labels = {"TwINFER": twinfer_name, best: f"{LABEL.get(best, best)} \n(best BEELINE)"}      [2026-11-19: "(BEELINE)" for a chosen method]
    labels = {"TwINFER": twinfer_name, best: f"{CHOSEN_LABEL.get(best, best)} \n(BEELINE)" if args.beeline_method else f"{LABEL.get(best, best)} \n(best BEELINE)"}
    rows = []
    for ax, method in zip(axes[1:], ["TwINFER", best]):
        chosen = picks[method]
        missed = [e for e in truth if e not in chosen]
        edges = [(s, t, OK, "-") if (s, t) in truth else (s, t, WRONG, WRONG_STYLE) for (s, t) in sorted(chosen)] + [(s, t, MISSED, MISSED_STYLE) for (s, t) in missed]
        signs = {e: truth[e] for e in missed}                                     # missed edges (grey dashed) are reference edges: the true sign, in every panel
        if method == "TwINFER":                                                    # TwINFER's sign (that of rho_cross in the direction of the edge) only on the correct edges
            signs.update({(s, t): (1 if rho_cross[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
        if method in SIGNED_BEELINE:                                               # [2026-11-15 added: a BEELINE method with a sign (signed partial / Spearman correlation, SCSGL weight): its sign on the correct edges]
            w = beeline_signed.groupby(level=[0, 1]).mean()
            signs.update({(s, t): (1 if w[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
            found = [e for e in chosen if e in truth]
            print(f"{method} sign of the weight matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
        draw(ax, np.zeros((n, n)), names, labels[method], edges, signs, pos=layout)
        hit = sum(1 for e in chosen if e in truth)
        print(f"{method}: {len(chosen)} edges drawn, {hit} of {k} true edges found, {len(chosen) - hit} wrong")
        if method == "TwINFER":
            found = [e for e in chosen if e in truth]
            print(f"TwINFER sign of rho_cross matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
    for s in range(n):
        for t in range(n):
            if s != t:
                rows.append(dict(source=names[s], target=names[t], true_edge=(s, t) in truth, sign=truth.get((s, t), 0), twinfer_score=twinfer_score.get((s, t), np.nan),
                                 twinfer_rho_cross=rho_cross.get((s, t), np.nan), twinfer_selected=(s, t) in picks["TwINFER"], beeline_method=best,
                                 beeline_score=beeline_score.get((s, t), np.nan), beeline_selected=(s, t) in picks[best]))
    pd.DataFrame(rows).to_csv(Path(args.plot_data) / f"real_inferred_network_{args.network}{suffix}.csv", index=False)
    # fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.03)     # [2026-11-09 replaced fig.tight_layout(): the page is 230 pt wide]
    # edge = (0.005 * 230 + args.side_margin_pt) / page                             # [2026-11-15: same panels, the side margins added]
    # fig.subplots_adjust(left=edge, right=1 - edge, top=0.86, bottom=0.01, wspace=0.03)
    edge = (0.005 * 230 + args.side_margin_pt) / page                             # [2026-11-16: panels keep their width; the gaps grow by --panel_gap_pt]
    fig.subplots_adjust(left=edge, right=1 - edge, top=0.86, bottom=0.01, wspace=(0.03 * panel + args.panel_gap_pt) / panel)
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "inferred_networks" / ("directed" if args.score == "directed" else "cross_time")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"real_inferred_network_{args.network}{suffix}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
