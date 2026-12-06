"""The network inferred by TwINFER (one time point, undirected) and by the best BEELINE method, drawn next to the ground truth, for one real-network simulation. Undirected version of plot_inferred_network.py.

One row of three panels, 230 pt wide, same circular order of the genes in all three (twinfer.plotting.network_plots.low_crossing_circle):
  ground truth   the true gene pairs (an edge in either direction, or both, is one pair; self-loops are not pairs), drawn as plain lines; the self-loops (autoregulation) are drawn as plain loops in this panel only
  TwINFER        the k highest-scoring gene pairs of |z_rho_Delta| (design same_time: one time point), k = number of true pairs
  best BEELINE   the same for the BEELINE method with the highest undirected AUPRC x base rate on this network (the score of a pair is the larger of its two directions)
Scores are averaged over the 10 simulation replicates of the network before the top-k is taken; a pair tied with the k-th score is kept (so more than k pairs can be drawn).
Colours of the inferred panels: black line = a true pair, red dotted line = a wrong pair, grey dashed line = a true pair that was not recovered. No arrowheads, no signs.

PDF: <output>/inferred_networks/unsigned_undirected/real_inferred_network_<network>_undirected.pdf (230 pt wide, text in real points).
Inputs  : <simulation_folder>/<network>/{GroundTruthNetwork.csv, gene_order.txt}
          <analysis_data>/twinfer_scores/same_time/<network>/<network>_rep<k>.csv   (run_twinfer.py, design same_time: z_rho_Delta)
          <analysis_data>/beeline_output/same_time/<network>/simrep<k>/<METHOD>/rankedEdges.csv   (BEELINE)
          <plot_data>/replicates.csv                                             (to choose the best BEELINE method, design same_time)
Outputs : <plot_data>/real_inferred_network_<network>_undirected.csv (every gene pair: truth, scores, selected by each method), the PDF above
Usage   : source env.sh; python plot_inferred_network_undirected.py [--network HSC]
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
# LABEL = {"GRNBOOST2": "GRNBoost2"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
# CHOSEN_LABEL = {"GRNBOOST2": "GRNBoost2", "SPEARMAN": "Spearman"}      # [2026-11-19 added: panel name of a method chosen with --beeline_method]      [2026-11-25 replaced]
CHOSEN_LABEL = {"GRNBOOST2": "GRNBoost2", "SPEARMAN": "co-expression"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
OK, WRONG, MISSED = "#111111", "#d62728", "#999999"
MISSED_STYLE = (0, (4, 3))
WRONG_STYLE = ":"


def draw(ax, n, label, node_labels, edges, pos):
    """The package's plot_grn with every edge undirected. edges: [(i, j, colour, linestyle)] with i < j."""
    m = np.zeros((n, n))
    for i, j, _, _ in edges:
        m[i, j] = 1.0
    plot_grn(m, **SPACING, node_labels=node_labels, ax=ax, show_colorbar=False, fixed_pos=pos, font_size=4, label_font_size=5, node_radius=0.04, figsize=(11, 11), edge_linewidth=0.8, node_edge_width=0.5,
             label_distance=1.2, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, terminal_depth_step=0.0,
             undirected_edges={(i, j) for i, j, _, _ in edges}, edge_colors={(i, j): c for i, j, c, _ in edges}, edge_styles={(i, j): st for i, j, _, st in edges if st != "-"})
    ax.text(0.5, 1.03, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.0)


def top_k(scores, k):
    """Pairs with a score >= the k-th highest (NaN never selected)."""
    s = scores.dropna().sort_values(ascending=False)
    return set(s.index[s >= s.iloc[k - 1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="HSC")
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    parser.add_argument("--beeline_method", default=None, choices=BEELINE, help="draw this BEELINE method in the third panel instead of the best one; files get the suffix _<method> (lower case) [2026-11-19 added: Spearman panels]")
    args = parser.parse_args()
    suffix = f"_{args.beeline_method.lower()}" if args.beeline_method else ""      # [2026-11-19 added]
    names = pd.read_csv(Path(args.simulation_folder) / args.network / "gene_order.txt", sep="\t").name.tolist()
    n = len(names)
    gt = pd.read_csv(Path(args.simulation_folder) / args.network / "GroundTruthNetwork.csv")
    matrix = np.zeros((n, n))
    for x, y, t in zip(gt.Gene1, gt.Gene2, gt.Type):
        matrix[int(x[5:]) - 1, int(y[5:]) - 1] = 1.0 if t == "+" else -1.0
    truth = {(i, j) for i in range(n) for j in range(i + 1, n) if matrix[i, j] != 0 or matrix[j, i] != 0}      # unordered pairs, i < j
    k = len(truth)
    layout = low_crossing_circle(n, list(truth), radius=0.27)
    scores_dir = Path(args.analysis_data) / "twinfer_scores" / "same_time" / args.network
    reps = sorted(int(re.search(r"_rep(\d+)\.csv$", f.name).group(1)) for f in scores_dir.glob(f"{args.network}_rep*.csv"))
    tw = []
    for r in reps:
        z = pd.read_csv(scores_dir / f"{args.network}_rep{r}.csv")
        a, b = z.gene_1.str[5:].astype(int) - 1, z.gene_2.str[5:].astype(int) - 1
        tw.append(pd.Series(z.z_rho_Delta.abs().to_numpy(), index=pd.MultiIndex.from_arrays([np.minimum(a, b), np.maximum(a, b)])))
    twinfer_score = pd.concat(tw, axis=1).mean(axis=1)
    table = pd.read_csv(Path(args.plot_data) / "replicates.csv")
    table = table[(table.design == "same_time") & (table.network == args.network) & table.method.isin(BEELINE)]
    best = table.groupby("method").auprc_x.mean().idxmax()
    if args.beeline_method:                                                    # [2026-11-19 added: a chosen BEELINE method instead of the best one]
        best = args.beeline_method
    bl = []
    for r in reps:
        e = pd.read_csv(Path(args.analysis_data) / "beeline_output" / "same_time" / args.network / f"simrep{r}" / best / "rankedEdges.csv", sep="\t")
        e = e[e.Gene1 != e.Gene2]
        a, b = e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1
        pair = pd.Series(e.EdgeWeight.abs().to_numpy(), index=pd.MultiIndex.from_arrays([np.minimum(a, b), np.maximum(a, b)]))
        bl.append(pair.groupby(level=[0, 1]).max())                                  # a pair scores the larger of its two directions
    beeline_score = pd.concat(bl, axis=1).mean(axis=1)
    picks = {"TwINFER": top_k(twinfer_score, k), best: top_k(beeline_score, k)}
    # labels = {"TwINFER": r"TwINFER $|z_{\rho_{\Delta}}|$", best: f"{LABEL.get(best, best)} \n(best BEELINE)"}      [2026-11-19: "(BEELINE)" for a chosen method]
    labels = {"TwINFER": r"TwINFER $|z_{\rho_{\Delta}}|$", best: f"{CHOSEN_LABEL.get(best, best)} \n(BEELINE)" if args.beeline_method else f"{LABEL.get(best, best)} \n(best BEELINE)"}
    node_labels = names
    fig, axes = plt.subplots(1, 3, figsize=(230 / 72, 100 / 72))               # exactly 230 pt wide, one row; all text in real points
    loops = [(i, i, OK, "-") for i in range(n) if matrix[i, i] != 0]                      # autoregulation, drawn in the ground-truth panel only (plain loops; it is not scored)
    draw(axes[0], n, "ground truth", node_labels, [(i, j, OK, "-") for i, j in sorted(truth)] + loops, layout)
    for ax, method in zip(axes[1:], ["TwINFER", best]):
        chosen = picks[method]
        edges = [(i, j, OK, "-") if (i, j) in truth else (i, j, WRONG, WRONG_STYLE) for (i, j) in sorted(chosen)] + [(i, j, MISSED, MISSED_STYLE) for (i, j) in sorted(truth - chosen)]
        draw(ax, n, labels[method], node_labels, edges, layout)
        hit = len(chosen & truth)
        print(f"{method}: {len(chosen)} pairs drawn, {hit} of {k} true pairs found, {len(chosen) - hit} wrong")
    rows = [dict(gene_1=names[i], gene_2=names[j], true_pair=(i, j) in truth, twinfer_score=twinfer_score.get((i, j), np.nan), twinfer_selected=(i, j) in picks["TwINFER"], beeline_method=best,
                 beeline_score=beeline_score.get((i, j), np.nan), beeline_selected=(i, j) in picks[best]) for i in range(n) for j in range(i + 1, n)]
    pd.DataFrame(rows).to_csv(Path(args.plot_data) / f"real_inferred_network_{args.network}_undirected{suffix}.csv", index=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.03)
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "inferred_networks" / "unsigned_undirected"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"real_inferred_network_{args.network}_undirected{suffix}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
