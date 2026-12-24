"""The network inferred by TwINFER (directed) and by the best BEELINE method, drawn next to the ground truth, for one synthetic network.

Three panels, same layout; no radial staggering of crowded arrowheads (terminal_depth_step=0), so every head ends on its node (a circular order of the genes with few crossing edges, twinfer.plotting.network_plots.low_crossing_circle):
  ground truth   the directed edges of the connectivity matrix, drawn with the package's plot_grn (twinfer.plotting.network_plots; blue arrowhead = activation, red bar = repression); the self-loops (autoregulation) are drawn in the ground-truth panel only: neither method infers autoregulation, so the inferred panels have none, and they are not scored
  TwINFER        the k highest-scoring ordered pairs of the directed z-score z_rho_dag_minus_rho_s (z of |rho_cross| - |rho_s|, as in compute_metrics.py), k = number of true directed edges (self-loops excluded)
  best BEELINE   the same for the BEELINE method with the highest directed AUPRC x base rate on this network
Scores are averaged over the 10 simulation replicates of the network before the top-k is taken; a pair tied with the k-th score is kept (so more than k edges can be drawn).
Colours of the inferred panels: black arrow = a true edge in the right direction, red dotted arrow = a wrong edge (not in the ground truth, or the true edge in the opposite direction), grey dashed arrow = a true edge
that was not recovered. The direction of an inferred edge is its direction in the ranking. The correct TwINFER edges carry a sign, the sign of the replicate-averaged rho_cross in that direction (positive = arrowhead, negative = bar); wrong TwINFER edges and all BEELINE edges carry no sign (arrowheads). Missed (grey dashed) edges are reference edges of the ground truth and carry the true sign in every panel. Panel names are written above the panels (no title); the counts of found and wrong edges are printed, not drawn.

PDFs: <output>/inferred_networks/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed (inferred_networks: directed or cross_time). Default output: <project>/final_plots/benchmarks/<synthetic_network|real_network>.
Inputs  : <input_folder>/<set>/<network>.txt                                    (connectivity matrix, rows = regulators)
          <analysis_data>/twinfer_scores/directed/<set>/<network>_rep<k>.csv     (run_twinfer.py, scheme directed)
          <beeline_folder>/<set>/<network>/simrep<k>/<METHOD>/rankedEdges.csv    (BEELINE; the old two-time-point runs of the same clone split)
          <plot_data>/replicates_directed.csv                                    (to choose the best BEELINE method)
Outputs : <plot_data>/synthetic_inferred_network_<network>.csv (every ordered pair: truth, scores, selected by each method), <output>/synthetic_inferred_network_<network>.pdf
Usage   : source env.sh; python plot_inferred_network.py [--network grn_n10_e10_c8_a5_pos50_rep0] [--set cycle_chain_autoreg_networks] [--score directed|cross_time]
          --score cross_time ranks by plain |rho_cross| (no |rho_s| subtracted) and writes inferred_network_<network>_cross_time.pdf/.csv
Requires: numpy, pandas, matplotlib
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
SPACING = dict(terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)

from twinfer.utils.paths import get_data_root
from paper_analysis.benchmarks.plot_code.benchmark_plots import f1_of, radar_select, top_k

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"})
plt.rcParams["lines.scale_dashes"] = False                         # dash / dot lengths in absolute points: with thin edges the scaled pattern (0.25 pt dots) looks solid

BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
SIGNED_BEELINE = ["SPEARMAN", "PPCOR", "SCSGL"]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
CHOSEN_LABEL = {"GRNBOOST2": "GRNBoost2", "SPEARMAN": "co-expression"}  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
NODE_R = 0.06                      # node radius in axes units (unit square)
OK, WRONG, MISSED = "#111111", "#8d2c2d", "#999999"
MISSED_STYLE = (0, (4, 3))
WRONG_STYLE = ":"


EDGE_LINEWIDTH = 0.8


# %% Functions
def draw(ax, matrix, label, edges=None, signs=None, pos=None):
    """The package's plot_grn (colours of the weights: activation blue arrowhead, repression red bar). edges: [(source, target, colour, linestyle)] for an inferred network, whose edges are drawn
    as arrowheads, or, when signs = {(source, target): +1/-1} is given, as arrowhead (+1) or bar (-1), in the colour given; for the ground truth edges=None."""
    if edges is None:
        plot_grn(matrix, **SPACING, node_labels=[f"$g_{{{i + 1}}}$" for i in range(len(matrix))], ax=ax, show_colorbar=False, fixed_pos=pos, font_size=5, label_font_size=6, node_radius=0.055, figsize=(11, 11), edge_linewidth=EDGE_LINEWIDTH, node_edge_width=0.5, label_distance=1.25, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, terminal_depth_step=0.0)
    else:
        m = np.zeros_like(matrix, dtype=float)
        for s, t, _, _ in edges:
            m[s, t] = 1.0
        plot_grn(m, **SPACING, node_labels=[f"$g_{{{i + 1}}}$" for i in range(len(matrix))], ax=ax, show_colorbar=False, fixed_pos=pos, font_size=5, label_font_size=6, node_radius=0.055, figsize=(11, 11), edge_linewidth=EDGE_LINEWIDTH, node_edge_width=0.5, label_distance=1.25, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, terminal_depth_step=0.0,
                 edge_colors={(s, t): c for s, t, c, _ in edges}, edge_signs=signs, edge_styles={(s, t): st for s, t, _, st in edges if st != "-"})
    ax.text(0.5, 1.03, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.0)


def main():
    """Command line entry point of the script: the network inferred by TwINFER (directed) and by the best BEELINE method, drawn next to the ground truth, for one synthetic network."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="grn_n10_e10_c8_a5_pos50_rep0")
    parser.add_argument("--set", default="cycle_chain_autoreg_networks")
    parser.add_argument("--score", default="directed", choices=["directed", "cross_time"], help="directed: z-score of |rho_cross| - |rho_s|;  cross_time: plain |rho_cross|")
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--beeline_folder", default=str(FIGURE / "analysis_data" / "beeline_output" / "t1_t20"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    parser.add_argument("--natural_order", action="store_true", help="genes in index order g1 ... gn around the circle instead of the low-crossing order ")
    parser.add_argument("--best_by", default="auprc_x", choices=["auprc_x", "topk_f1"], help="metric that chooses the best BEELINE method on this network (mean over its replicates) ")
    parser.add_argument("--replicate", default="best_f1", choices=["mean", "best_f1"], help="mean: scores averaged over the replicates, then the top k; best_f1: each panel shows ONE replicate, the one with the method's best top-k F1 in replicates_directed.csv, selected with the radar top-k rule (radar_select) ")  # user: only best-replicate inferred networks are final; replicate-averaged plots archived (_archive/inferred_network_replicate_averaged_20261126)
    parser.add_argument("--edge_linewidth", type=float, default=0.8, help="line width of every edge in pt (all three panels) ")
    parser.add_argument("--beeline_method", default=None, choices=BEELINE, help="draw this BEELINE method in the third panel instead of the best one; files get the suffix _<method> (lower case) ")
    parser.add_argument("--grid", action="store_true", help="2 x 2 panels: ground truth | co-expression (SPEARMAN, the co-expression baseline) / TwINFER | best BEELINE; files get the suffix _2x2")
    args = parser.parse_args()
    global EDGE_LINEWIDTH
    EDGE_LINEWIDTH = args.edge_linewidth
    Path(args.output).mkdir(parents=True, exist_ok=True)
    suffix = "" if args.score == "directed" else "_cross_time"
    if args.beeline_method:
        suffix += f"_{args.beeline_method.lower()}"
    if args.grid:
        suffix += "_2x2"
    matrix = pd.read_csv(Path(args.input_folder) / args.set / f"{args.network}.txt", header=None).to_numpy()
    n = len(matrix)
    truth = {(i, j): int(matrix[i, j]) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0}
    self_loops = [i for i in range(n) if matrix[i, i] != 0]
    k = len(truth)
    layout = low_crossing_circle(n, list(truth))                           # one circular order with few crossing edges, used by all three panels
    if args.natural_order:
        angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n, endpoint=False)
        layout = {g: np.array([0.5 + 0.36 * np.cos(angles[g]), 0.5 + 0.36 * np.sin(angles[g])]) for g in range(n)}
    matrix_off = matrix.astype(float)                                       # the diagonal (autoregulation) is drawn by plot_grn; it is not scored
    reps = sorted(int(re.search(r"_rep(\d+)\.csv$", f.name).group(1)) for f in (Path(args.analysis_data) / "twinfer_scores" / "directed" / args.set).glob(f"{args.network}_rep*.csv"))
    # TwINFER directed score, averaged over the simulation replicates
    tw, rho = [], []
    for r in reps:
        score_file = Path(args.analysis_data) / "twinfer_scores" / "directed" / args.set / f"{args.network}_rep{r}.csv"
        z = pd.read_csv(score_file)
        a, b = z.gene_1.str[5:].astype(int) - 1, z.gene_2.str[5:].astype(int) - 1
        rho.append(pd.concat([pd.Series(z.rho_cross_12.to_numpy(), index=pd.MultiIndex.from_arrays([a, b])), pd.Series(z.rho_cross_21.to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]))
        # shared = z.rho_s.abs() if args.score == "directed" else 0.0                     # cross_time: plain |rho_cross|, nothing subtracted  # old directed score: plain |rho_cross| - |rho_s|
        # tw.append(pd.concat([pd.Series((z.rho_cross_12.abs() - shared).to_numpy(), index=pd.MultiIndex.from_arrays([a, b])),
        #                      pd.Series((z.rho_cross_21.abs() - shared).to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]))
        if args.score == "directed":                                           # z-score of |rho_cross| - |rho_s|, the score of compute_metrics.py
            missing = [c for c in ("z_rho_dag_minus_rho_s_12", "z_rho_dag_minus_rho_s_21") if c not in z]
            if missing:
                raise ValueError(f"{score_file}: missing {missing}; rerun run_twinfer.py with --variance exact")
            s12, s21 = z.z_rho_dag_minus_rho_s_12, z.z_rho_dag_minus_rho_s_21
        else:                                                                  # cross_time: plain |rho_cross|
            s12, s21 = z.rho_cross_12.abs(), z.rho_cross_21.abs()
        tw.append(pd.concat([pd.Series(s12.to_numpy(), index=pd.MultiIndex.from_arrays([a, b])), pd.Series(s21.to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]))
    twinfer_score = pd.concat(tw, axis=1).mean(axis=1)
    rho_cross = pd.concat(rho, axis=1).mean(axis=1)                        # signed cross-time correlation of X at 1 h with Y at 20 h, mean over the replicates
    # best BEELINE method on this network (directed AUPRC x base rate, mean over its replicates)
    table = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
    table = table[(table.network == args.network) & table.method.isin(BEELINE)]
    best = table.groupby("method")[args.best_by].mean().idxmax()
    if args.beeline_method:
        best = args.beeline_method
    bl = []
    bl_signed = []
    for r in reps:
        e = pd.read_csv(Path(args.beeline_folder) / args.set / args.network / f"simrep{r}" / best / "rankedEdges.csv", sep="\t")
        e = e[e.Gene1 != e.Gene2]
        bl.append(pd.Series(e.EdgeWeight.abs().to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])))
        bl_signed.append(pd.Series(e.EdgeWeight.to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])))
    beeline_score = pd.concat(bl, axis=1).mean(axis=1)
    beeline_signed = pd.concat(bl_signed, axis=1).mean(axis=1)
    picks = {"TwINFER": top_k(twinfer_score, k), best: top_k(beeline_score, k)}
    if args.replicate == "best_f1":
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
        beeline_signed = bl_signed[reps.index(chosen_rep[best][0])]
        picks = {"TwINFER": radar_select(twinfer_score, n, k, args.score != "directed"), best: radar_select(beeline_score, n, k, True)}
        for name in picks:
            r, f1_table = chosen_rep[name]
            f1 = f1_of(picks[name], truth, k)
            assert abs(f1 - f1_table) < 1e-9, (name, r, f1, f1_table)
            print(f"{name}: replicate {r} (best top-k F1 {f1_table:.3f}; recomputed here {f1:.3f})")
    signed_w = {best: beeline_signed}  # signed weights per BEELINE panel
    CO = "SPEARMAN"
    if args.grid:
        assert best != CO, "best BEELINE method is the co-expression baseline itself; use --beeline_method"
        cbl, cbs = [], []
        for r in reps:
            e = pd.read_csv(Path(args.beeline_folder) / args.set / args.network / f"simrep{r}" / CO / "rankedEdges.csv", sep="\t")
            e = e[e.Gene1 != e.Gene2]
            idx = pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])
            cbl.append(pd.Series(e.EdgeWeight.abs().to_numpy(), index=idx)); cbs.append(pd.Series(e.EdgeWeight.to_numpy(), index=idx))
        if args.replicate == "best_f1":
            sub = allreps[allreps.method == CO].sort_values(rcol)
            cr, cf = int(sub.loc[sub.topk_f1.idxmax(), rcol]), float(sub.topk_f1.max())
            co_score, signed_w[CO] = cbl[reps.index(cr)].groupby(level=[0, 1]).max(), cbs[reps.index(cr)]
            picks[CO] = radar_select(co_score, n, k, True)
            assert abs(f1_of(picks[CO], truth, k) - cf) < 1e-9, (CO, cr, cf)
            print(f"{CO}: replicate {cr} (best top-k F1 {cf:.3f}; recomputed here {f1_of(picks[CO], truth, k):.3f})")
        else:
            co_score, signed_w[CO] = pd.concat(cbl, axis=1).mean(axis=1), pd.concat(cbs, axis=1).mean(axis=1)
            picks[CO] = top_k(co_score, k)
    if args.grid:
        fig, grid = plt.subplots(2, 2, figsize=(160 / 72, 190 / 72))
        axes = [grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1]]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(230 / 72, 100 / 72))               # exactly 230 pt wide, one row; all text in real points
    draw(axes[0], matrix_off, "ground truth", pos=layout)
    twinfer_name = r"TwINFER $z(|\hat{\rho}^{\dagger}| - |\hat{\rho}_{s}|)$" if args.score == "directed" else r"TwINFER $|\hat{\rho}^{\dagger}|$"
    names = {"TwINFER": twinfer_name, best: f"{CHOSEN_LABEL.get(best, best)} \n(BEELINE)" if args.beeline_method else f"{LABEL.get(best, best)} \n(best BEELINE)"}
    names[CO] = "co-expression"
    rows = []
    for ax, method in zip(axes[1:], ([CO] if args.grid else []) + ["TwINFER", best]):
        chosen = picks[method]
        edges = [(s, t, OK, "-") if (s, t) in truth else (s, t, WRONG, WRONG_STYLE) for (s, t) in sorted(chosen)] + [(s, t, MISSED, MISSED_STYLE) for (s, t) in truth if (s, t) not in chosen]
        missed = [e for e in truth if e not in chosen]
        signs = {e: truth[e] for e in missed}                                     # missed edges (grey dashed) are reference edges: the true sign, in every panel
        if method == "TwINFER":                                                    # TwINFER's sign (that of rho_cross in the direction of the edge) only on the correct edges
            signs.update({(s, t): (1 if rho_cross[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
        if method in SIGNED_BEELINE:
            w = signed_w[method].groupby(level=[0, 1]).mean()
            signs.update({(s, t): (1 if w[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
            found = [e for e in chosen if e in truth]
            print(f"{method} sign of the weight matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
        draw(ax, matrix_off, names[method], edges, signs, pos=layout)
        if method == "TwINFER":
            found = [e for e in chosen if e in truth]
            print(f"TwINFER sign of rho_cross matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
        hit = sum(1 for e in chosen if e in truth)
        print(f"{method}: {len(chosen)} edges drawn, {hit} of {k} true edges found, {len(chosen) - hit} wrong")
    for s in range(n):
        for t in range(n):
            if s != t:
                rows.append(dict(source=f"gene_{s + 1}", target=f"gene_{t + 1}", true_edge=(s, t) in truth, sign=truth.get((s, t), 0), twinfer_score=twinfer_score.get((s, t), np.nan),
                                 twinfer_selected=(s, t) in picks["TwINFER"], twinfer_rho_cross=rho_cross.get((s, t), np.nan), beeline_method=best, beeline_score=beeline_score.get((s, t), np.nan), beeline_selected=(s, t) in picks[best]))
                if args.grid:
                    rows[-1].update(coexpression_score=co_score.get((s, t), np.nan), coexpression_selected=(s, t) in picks[CO])
    pd.DataFrame(rows).to_csv(Path(args.plot_data) / f"synthetic_inferred_network_{args.network}{suffix}.csv", index=False)
    if args.grid:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.05, hspace=0.12)
    else:
        fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.03)
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "inferred_networks" / ("directed" if args.score == "directed" else "cross_time")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"synthetic_inferred_network_{args.network}{suffix}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


# %% Main
if __name__ == "__main__":
    main()
