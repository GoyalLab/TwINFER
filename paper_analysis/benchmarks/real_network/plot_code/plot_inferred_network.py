"""One real network: the true edges, the edges inferred by TwINFER and those inferred by the best other method.

Each method shows its k highest-scoring ordered pairs, k = number of true edges (self-loops are drawn in the first panel only).
TwINFER ranks by the z-score of |rho_dag| - |rho_s|. Each panel shows the simulation with the best top-k F1 of that method
(--replicate mean: scores averaged over the simulations instead).
  correct edge   black; arrowhead = activation, bar = repression, for the methods that give a sign
  wrong edge     red, dotted
  missed edge    grey, dashed, with its true sign

Input     <simulation_folder>/<network>/{GroundTruthNetwork.csv,gene_order.txt}
          <analysis_data>/twinfer_scores/two_time_points/<network>/<network>_rep<k>.csv
          <analysis_data>/beeline_output/two_time_points/<network>/simrep<k>/<METHOD>/rankedEdges.csv
          <plot_data>/replicates_directed.csv    (compute_metrics.py)
Output    <plot_data>/real_inferred_network_<network>[_<suffix>].csv    every ordered pair with its scores
          <output>/inferred_networks/directed/real_inferred_network_<network>[_<suffix>].pdf
Example   source env.sh; python plot_inferred_network.py --network B_cell_activation --clean_names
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
from twinfer.plotting.network_plots import low_crossing_circle, plot_grn

# %% Settings
ACTIVATION_COLOUR, REPRESSION_COLOUR = "#2c52a0", "#d03031"
SPACING = dict(terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)

from twinfer.utils.paths import get_data_root
from paper_analysis.benchmarks.plot_code.benchmark_plots import f1_of, radar_select, top_k

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update(
    {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"}
)

BEELINE = ["GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
SIGNED_BEELINE = ["SPEARMAN", "PPCOR", "SCSGL"]
LABEL = {"GENIE3_JITTER": "GENIE3 (jitter)", "SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}
CHOSEN_LABEL = {"GENIE3_JITTER": "GENIE3 (jitter)", "GRNBOOST2": "GRNBoost2", "SPEARMAN": "co-expression"}
OK, WRONG, MISSED = "#111111", "#8d2c2d", "#999999"
MISSED_STYLE = (0, (4, 3))
WRONG_STYLE = ":"


# --clean_names: gene names as in Singh et al. 2005, Fig. 3
CLEAN_NAME = {"PU_1": "PU.1", "C_EBPa": "C/EBPα", "IL_7R": "IL-7R", "GATA_1": "GATA-1", "Notch_1": "Notch-1", "PAX5": "Pax-5"}
NODE_RADIUS, LABEL_FONT_SIZE, CIRCLE_RADIUS = 0.04, 5, 0.27
EDGE_LINEWIDTH = 0.8


# %% Functions
def draw(ax, matrix, names, label, edges=None, signs=None, pos=None):
    """Draw one network with plot_grn.

    edges: [(source, target, colour, linestyle)] of an inferred network, None for the true network.
    signs: {(source, target): +1 or -1}, arrowhead or bar; edges without a sign get an arrowhead."""
    if edges is None:
        plot_grn(
            matrix,
            **SPACING,
            node_labels=names,
            ax=ax,
            show_colorbar=False,
            fixed_pos=pos,
            font_size=4,
            label_font_size=LABEL_FONT_SIZE,
            node_radius=NODE_RADIUS,
            figsize=(11, 11),
            edge_linewidth=EDGE_LINEWIDTH,
            node_edge_width=0.5,
            label_distance=1.2,
            label_anchored=True,
            label_fontweight="normal",
            label_halo=False,
            edge_halo=False,
            terminal_depth_step=0.0,
            edge_colors={
                (i, j): ACTIVATION_COLOUR if matrix[i, j] > 0 else REPRESSION_COLOUR
                for i in range(len(matrix))
                for j in range(len(matrix))
                if matrix[i, j] != 0
            },
        )
    else:
        m = np.zeros_like(matrix, dtype=float)
        for s, t, _, _ in edges:
            m[s, t] = 1.0
        plot_grn(
            m,
            **SPACING,
            node_labels=names,
            ax=ax,
            show_colorbar=False,
            fixed_pos=pos,
            font_size=4,
            label_font_size=LABEL_FONT_SIZE,
            node_radius=NODE_RADIUS,
            figsize=(11, 11),
            edge_linewidth=EDGE_LINEWIDTH,
            node_edge_width=0.5,
            label_distance=1.2,
            label_anchored=True,
            label_fontweight="normal",
            label_halo=False,
            edge_halo=False,
            terminal_depth_step=0.0,
            edge_colors={(s, t): c for s, t, c, _ in edges},
            edge_signs=signs,
            edge_styles={(s, t): st for s, t, _, st in edges if st != "-"},
        )
    ax.text(0.5, 1.03, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.0)


def spread_wrong_circle(n, true_edges, wrong_edges, weight, radius=0.27, n_restarts=12, n_steps=4000, seed=0):
    """Circular layout with few crossings of the true edges that also separates the nodes joined by wrong edges.

    Cost = crossings + 0.01 x chord length (as low_crossing_circle) + weight x crowding of the wrong edges, minimised by simulated
    annealing on node swaps with a fixed seed. Returns {node: position}."""
    chords = sorted({tuple(sorted((int(a), int(b)))) for a, b in true_edges if a != b})
    count = np.zeros(n)
    for a, b in {tuple(sorted(e)) for e in wrong_edges}:
        count[a] += 1
        count[b] += 1
    hot = [u for u in range(n) if count[u] > 0]
    wrong_pairs = sorted({tuple(sorted(e)) for e in wrong_edges})
    rng = np.random.default_rng(seed)

    def parts(order):
        """Crossings, total chord length and crowding of a node order on the circle."""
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
        crowd = sum(1.0 / min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) ** 2 for u, v in wrong_pairs) \
            + 0.1 * sum(count[u] * count[v] / min(abs(place[u] - place[v]), n - abs(place[u] - place[v])) for x, u in enumerate(hot) for v in hot[x + 1:])
        return crossings, length, crowd

    def cost(order):
        """Layout cost of a node order: crossings + 0.01 x length + weight x crowding."""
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
    print(
        f"spread_wrong layout: {crossings} crossings of true edges, wrong edges between neighbours {gaps.count(1)}, "
        f"two apart {gaps.count(2)} (of {len(gaps)}), crowding {crowd:.2f}"
    )
    angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n, endpoint=False)
    return {int(node): np.array([0.5 + radius * np.cos(angles[k]), 0.5 + radius * np.sin(angles[k])]) for k, node in enumerate(best_order)}


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="HSC")
    parser.add_argument(
        "--spread_wrong",
        type=float,
        default=0.0,
        help="> 0: circular order that also spreads the nodes with wrong predictions around the circle (weight of that term; "
        "spread_wrong_circle); 0 = the low-crossing order",
    )
    parser.add_argument(
        "--simulation_folder",
        default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"),
    )
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    parser.add_argument(
        "--clean_names",
        action="store_true",
        help="gene names of the source figure instead of the file-safe simulation names (B cell: IL-7R, GATA-1, Pax-5, PU.1, C/EBPα, Notch-1; others: _ -> -) ",
    )
    parser.add_argument(
        "--panel_gap_pt", type=float, default=0.0, help="extra space (pt) between neighbouring panels; panels keep their size, the page grows by twice this "
    )
    parser.add_argument(
        "--side_margin_pt",
        type=float,
        default=0.0,
        help="extra empty margin (pt) on the left and on the right of the page; panels keep their size, the page grows by twice this ",
    )
    parser.add_argument(
        "--best_by", default="auprc_x", choices=["auprc_x", "topk_f1"], help="metric that chooses the best other method (mean over the replicates)"
    )
    parser.add_argument(
        "--replicate",
        default="best_f1",
        choices=["mean", "best_f1"],
        help="best_f1: each panel shows the replicate with the method's best top-k F1; mean: scores averaged over the replicates",
    )
    parser.add_argument("--edge_linewidth", type=float, default=0.8, help="line width of every edge in pt (all three panels) ")
    parser.add_argument("--node_radius", type=float, default=0.04, help="node radius (axes units; the synthetic plot uses 0.055) ")
    parser.add_argument("--label_font_size", type=float, default=5, help="gene-name size in pt (synthetic: 6) ")
    parser.add_argument("--circle_radius", type=float, default=0.27, help="radius of the gene circle (axes units; synthetic: 0.36) ")
    parser.add_argument("--beeline_method", default=None, choices=BEELINE, help="draw this method instead of the best one; the files get the suffix _<method>")
    args = parser.parse_args()
    global EDGE_LINEWIDTH
    EDGE_LINEWIDTH = args.edge_linewidth
    global NODE_RADIUS, LABEL_FONT_SIZE, CIRCLE_RADIUS
    NODE_RADIUS, LABEL_FONT_SIZE, CIRCLE_RADIUS = args.node_radius, args.label_font_size, args.circle_radius
    Path(args.output).mkdir(parents=True, exist_ok=True)
    suffix = ""
    if args.beeline_method:
        suffix += f"_{args.beeline_method.lower()}"
    names =pd.read_csv(Path(args.simulation_folder) / args.network / "gene_order.txt", sep="\t").name.tolist()
    if args.clean_names:
        names = [CLEAN_NAME.get(g, g.replace("_", "-")) for g in names]
    n = len(names)
    gt = pd.read_csv(Path(args.simulation_folder) / args.network / "GroundTruthNetwork.csv")
    matrix = np.zeros((n, n))
    for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type):
        matrix[int(a[5:]) - 1, int(b[5:]) - 1] = 1.0 if t == "+" else -1.0
    truth = {(i, j): int(matrix[i, j]) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0}
    k = len(truth)
    layout = low_crossing_circle(n, list(truth), radius=CIRCLE_RADIUS)                           # the same layout in every panel
    matrix_all = matrix                                                    # with self-loops, for the first panel
    reps = sorted(
        int(re.search(r"_rep(\d+)\.csv$", f.name).group(1))
        for f in (Path(args.analysis_data) / "twinfer_scores" / "two_time_points" / args.network).glob(f"{args.network}_rep*.csv")
    )
    tw, rho = [], []
    for r in reps:
        score_file = Path(args.analysis_data) / "twinfer_scores" / "two_time_points" / args.network / f"{args.network}_rep{r}.csv"
        z = pd.read_csv(score_file)
        a, b = z.gene_1.str[5:].astype(int) - 1, z.gene_2.str[5:].astype(int) - 1
        rho.append(
            pd.concat(
                [
                    pd.Series(z.rho_dag_xy.to_numpy(), index=pd.MultiIndex.from_arrays([a, b])),
                    pd.Series(z.rho_dag_yx.to_numpy(), index=pd.MultiIndex.from_arrays([b, a])),
                ]
            )
        )
        # z-score of |rho_dag| - |rho_s|, the score of compute_metrics.py
        missing = [c for c in ("z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx") if c not in z]
        if missing:
            raise ValueError(f"{score_file}: missing {missing}; rerun run_twinfer.py with --variance exact")
        s12, s21 = z.z_rho_dag_minus_rho_s_xy, z.z_rho_dag_minus_rho_s_yx
        tw.append(
            pd.concat([pd.Series(s12.to_numpy(), index=pd.MultiIndex.from_arrays([a, b])), pd.Series(s21.to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))])
        )
    twinfer_score = pd.concat(tw, axis=1).mean(axis=1)
    rho_dag = pd.concat(rho, axis=1).mean(axis=1)                        # rho_dag of X at 1 h with Y at 20 h
    table = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
    table = table[(table.network == args.network) & table.method.isin(BEELINE)]
    best = table.groupby("method")[args.best_by].mean().idxmax()
    if args.beeline_method:
        best = args.beeline_method
    bl = []
    bl_signed = []
    for r in reps:
        e = pd.read_csv(Path(args.analysis_data) / "beeline_output" / "two_time_points" / args.network / f"simrep{r}" / best / "rankedEdges.csv", sep="\t")
        e = e[e.Gene1 != e.Gene2]
        bl.append(pd.Series(e.EdgeWeight.abs().to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])))
        bl_signed.append(
            pd.Series(e.EdgeWeight.to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1]))
        )
    beeline_score = pd.concat(bl, axis=1).mean(axis=1)
    beeline_signed = pd.concat(bl_signed, axis=1).mean(axis=1)
    picks = {"TwINFER": top_k(twinfer_score, k), best: top_k(beeline_score, k)}
    if args.replicate == "best_f1":
        allreps = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
        allreps = allreps[allreps.network == args.network]
        rcol = "sim_rep" if "sim_rep" in allreps.columns else "rep"
        chosen_rep = {}
        for method, name in (("TwINFER", "TwINFER"), (best, best)):
            sub = allreps[allreps.method == method].sort_values(rcol)
            chosen_rep[name] = (int(sub.loc[sub.topk_f1.idxmax(), rcol]), float(sub.topk_f1.max()))
        twinfer_score, rho_dag = tw[reps.index(chosen_rep["TwINFER"][0])], rho[reps.index(chosen_rep["TwINFER"][0])]
        twinfer_score, rho_dag = twinfer_score.groupby(level=[0, 1]).max(), rho_dag.groupby(level=[0, 1]).max()
        beeline_score = bl[reps.index(chosen_rep[best][0])].groupby(level=[0, 1]).max()
        beeline_signed = bl_signed[reps.index(chosen_rep[best][0])]
        picks = {"TwINFER": radar_select(twinfer_score, n, k, False), best: radar_select(beeline_score, n, k, True)}
        for name in picks:
            r, f1_table = chosen_rep[name]
            f1 = f1_of(picks[name], truth, k)
            assert abs(f1 - f1_table) < 1e-9, (name, r, f1, f1_table)
            print(f"{name}: replicate {r} (best top-k F1 {f1_table:.3f}; recomputed here {f1:.3f})")
    if args.spread_wrong > 0:
        wrong = [e for chosen in picks.values() for e in chosen if e not in truth]
        layout = spread_wrong_circle(n, list(truth), wrong, args.spread_wrong, radius=CIRCLE_RADIUS)
    panel = 230 * 0.99 / 3.06    # width of one panel in pt
    page = 230 + 2 * args.side_margin_pt + 2 * args.panel_gap_pt
    fig, axes = plt.subplots(1, 3, figsize=(page / 72, 100 / 72))
    draw(axes[0], matrix_all, names, "ground truth", pos=layout)
    twinfer_name = r"TwINFER $z(|\hat{\rho}^{\dagger}| - |\hat{\rho}_{s}|)$"
    labels = {"TwINFER": twinfer_name, best: f"{CHOSEN_LABEL.get(best, best)}" if args.beeline_method else f"{LABEL.get(best, best)} \n(best other method)"}
    rows = []
    for ax, method in zip(axes[1:], ["TwINFER", best]):
        chosen = picks[method]
        missed = [e for e in truth if e not in chosen]
        edges = [(s, t, OK, "-") if (s, t) in truth else (s, t, WRONG, WRONG_STYLE) for (s, t) in sorted(chosen)] + [
            (s, t, MISSED, MISSED_STYLE) for (s, t) in missed
        ]
        signs = {e: truth[e] for e in missed}                                     # missed edges: the true sign
        if method == "TwINFER":                                                    # correct edges: the sign of rho_dag
            signs.update({(s, t): (1 if rho_dag[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
        if method in SIGNED_BEELINE:
            w = beeline_signed.groupby(level=[0, 1]).mean()
            signs.update({(s, t): (1 if w[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
            found = [e for e in chosen if e in truth]
            print(f"{method} sign of the weight matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
        draw(ax, np.zeros((n, n)), names, labels[method], edges, signs, pos=layout)
        hit = sum(1 for e in chosen if e in truth)
        print(f"{method}: {len(chosen)} edges drawn, {hit} of {k} true edges found, {len(chosen) - hit} wrong")
        if method == "TwINFER":
            found = [e for e in chosen if e in truth]
            print(f"TwINFER sign of rho_dag matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
    for s in range(n):
        for t in range(n):
            if s != t:
                rows.append(
                    dict(
                        source=names[s],
                        target=names[t],
                        true_edge=(s, t) in truth,
                        sign=truth.get((s, t), 0),
                        twinfer_score=twinfer_score.get((s, t), np.nan),
                        twinfer_rho_dag=rho_dag.get((s, t), np.nan),
                        twinfer_selected=(s, t) in picks["TwINFER"],
                        beeline_method=best,
                        beeline_score=beeline_score.get((s, t), np.nan),
                        beeline_selected=(s, t) in picks[best],
                    )
                )
    pd.DataFrame(rows).to_csv(Path(args.plot_data) / f"real_inferred_network_{args.network}{suffix}.csv", index=False)
    edge = (0.005 * 230 + args.side_margin_pt) / page
    fig.subplots_adjust(left=edge, right=1 - edge, top=0.86, bottom=0.01, wspace=(0.03 * panel + args.panel_gap_pt) / panel)
    for artist in fig.findobj():                                       # no clipping masks, so the PDF is easy to edit
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "inferred_networks" / "directed"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"real_inferred_network_{args.network}{suffix}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


# %% Main
if __name__ == "__main__":
    main()
