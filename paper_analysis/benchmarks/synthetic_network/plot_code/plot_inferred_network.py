"""One synthetic network: the true edges, the edges inferred by TwINFER and those inferred by the best other method.

Each method shows its k highest-scoring ordered pairs, k = number of true edges (self-loops are drawn in the first panel only).
TwINFER ranks by the z-score of |rho_dag| - |rho_s|. Each panel shows the simulation with the best top-k F1 of that method
(--replicate mean: scores averaged over the simulations instead).
With --grid the co-expression network is added (2 x 2 panels).
  correct edge   black; arrowhead = activation, bar = repression, for the methods that give a sign
  wrong edge     red, dotted
  missed edge    grey, dashed, with its true sign

Input     <input_folder>/<set>/<network>.txt    signed matrix, rows = regulators, columns = targets
          <analysis_data>/twinfer_scores/directed/<set>/<network>_replicate<k>.csv
          <beeline_folder>/<set>/<network>/replicate<k>/<METHOD>/rankedEdges.csv
          <plot_data>/replicates_directed.csv    (compute_metrics.py)
Output    <plot_data>/synthetic_inferred_network_<network>[_<suffix>].csv    every ordered pair with its scores
          <output>/inferred_networks/directed/synthetic_inferred_network_<network>[_<suffix>].pdf
Example   python3 run_analysis.py inferred_network    (in ../analysis_code)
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
plt.rcParams.update(
    {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"}
)
plt.rcParams["lines.scale_dashes"] = False                         # dash lengths in points, not scaled with the line width

BEELINE = ["GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
SIGNED_BEELINE = ["SPEARMAN", "PPCOR", "SCSGL"]
LABEL = {"GENIE3_JITTER": "GENIE3 (jitter)", "SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2"}
CHOSEN_LABEL = {"GENIE3_JITTER": "GENIE3 (jitter)", "GRNBOOST2": "GRNBoost2", "SPEARMAN": "co-expression"}
OK, WRONG, MISSED = "#111111", "#8d2c2d", "#999999"
MISSED_STYLE = (0, (4, 3))
WRONG_STYLE = ":"


EDGE_LINEWIDTH = 0.8


# %% Functions
def draw(ax, matrix, label, edges=None, signs=None, pos=None):
    """Draw one network with plot_grn.

    edges: [(source, target, colour, linestyle)] of an inferred network, None for the true network.
    signs: {(source, target): +1 or -1}, arrowhead or bar; edges without a sign get an arrowhead."""
    if edges is None:
        plot_grn(
            matrix,
            **SPACING,
            node_labels=[f"$g_{{{i + 1}}}$" for i in range(len(matrix))],
            ax=ax,
            show_colorbar=False,
            fixed_pos=pos,
            font_size=5,
            label_font_size=6,
            node_radius=0.055,
            figsize=(11, 11),
            edge_linewidth=EDGE_LINEWIDTH,
            node_edge_width=0.5,
            label_distance=1.25,
            label_anchored=True,
            label_fontweight="normal",
            label_halo=False,
            edge_halo=False,
            terminal_depth_step=0.0,
        )
    else:
        m = np.zeros_like(matrix, dtype=float)
        for s, t, _, _ in edges:
            m[s, t] = 1.0
        plot_grn(
            m,
            **SPACING,
            node_labels=[f"$g_{{{i + 1}}}$" for i in range(len(matrix))],
            ax=ax,
            show_colorbar=False,
            fixed_pos=pos,
            font_size=5,
            label_font_size=6,
            node_radius=0.055,
            figsize=(11, 11),
            edge_linewidth=EDGE_LINEWIDTH,
            node_edge_width=0.5,
            label_distance=1.25,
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


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="grn_n10_e10_c5_a0_pos50_network1")
    parser.add_argument("--set", default="cycle_chain_autoreg_networks")
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--beeline_folder", default=str(FIGURE / "analysis_data" / "beeline_output" / "t1_t20"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    parser.add_argument("--natural_order", action="store_true", help="genes in index order g1 ... gn around the circle instead of the low-crossing order ")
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
    parser.add_argument("--beeline_method", default=None, choices=BEELINE, help="draw this method instead of the best one; the files get the suffix _<method>")
    parser.add_argument("--grid", action="store_true", help="2 x 2 panels with the co-expression network; the files get the suffix _2x2")
    args = parser.parse_args()
    global EDGE_LINEWIDTH
    EDGE_LINEWIDTH = args.edge_linewidth
    Path(args.output).mkdir(parents=True, exist_ok=True)
    suffix = ""
    if args.beeline_method:
        suffix += f"_{args.beeline_method.lower()}"
    if args.grid:
        suffix += "_2x2"
    matrix = pd.read_csv(Path(args.input_folder) / args.set / f"{args.network}.txt", header=None).to_numpy()
    n = len(matrix)
    truth = {(i, j): int(matrix[i, j]) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0}
    k = len(truth)
    layout = low_crossing_circle(n, list(truth))                           # the same layout in every panel
    if args.natural_order:
        angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n, endpoint=False)
        layout = {g: np.array([0.5 + 0.36 * np.cos(angles[g]), 0.5 + 0.36 * np.sin(angles[g])]) for g in range(n)}
    matrix_off = matrix.astype(float)                                       # the diagonal (autoregulation) is drawn by plot_grn; it is not scored
    replicates = sorted(
        int(re.search(r"_replicate(\d+)\.csv$", f.name).group(1))
        for f in (Path(args.analysis_data) / "twinfer_scores" / "directed" / args.set).glob(f"{args.network}_replicate*.csv")
    )
    # TwINFER score and rho_dag of every ordered pair, per replicate
    tw, rho = [], []
    for r in replicates:
        score_file = Path(args.analysis_data) / "twinfer_scores" / "directed" / args.set / f"{args.network}_replicate{r}.csv"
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
    # best other method on this network
    table = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
    table = table[(table.network == args.network) & table.method.isin(BEELINE)]
    best = table.groupby("method")[args.best_by].mean().idxmax()
    if args.beeline_method:
        best = args.beeline_method
    bl = []
    bl_signed = []
    for r in replicates:
        e = pd.read_csv(Path(args.beeline_folder) / args.set / args.network / f"replicate{r}" / best / "rankedEdges.csv", sep="\t")
        e = e[e.Gene1 != e.Gene2]
        bl.append(pd.Series(e.EdgeWeight.abs().to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])))
        bl_signed.append(
            pd.Series(e.EdgeWeight.to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1]))
        )
    beeline_score = pd.concat(bl, axis=1).mean(axis=1)
    beeline_signed = pd.concat(bl_signed, axis=1).mean(axis=1)
    picks = {"TwINFER": top_k(twinfer_score, k), best: top_k(beeline_score, k)}
    if args.replicate == "best_f1":
        all_replicates = pd.read_csv(Path(args.plot_data) / "replicates_directed.csv")
        all_replicates = all_replicates[all_replicates.network == args.network]
        chosen_replicate = {}
        for method, name in (("TwINFER", "TwINFER"), (best, best)):
            sub = all_replicates[all_replicates.method == method].sort_values("replicate")
            chosen_replicate[name] = (int(sub.loc[sub.topk_f1.idxmax(), "replicate"]), float(sub.topk_f1.max()))
        twinfer_score, rho_dag = tw[replicates.index(chosen_replicate["TwINFER"][0])], rho[replicates.index(chosen_replicate["TwINFER"][0])]
        twinfer_score, rho_dag = twinfer_score.groupby(level=[0, 1]).max(), rho_dag.groupby(level=[0, 1]).max()
        beeline_score = bl[replicates.index(chosen_replicate[best][0])].groupby(level=[0, 1]).max()
        beeline_signed = bl_signed[replicates.index(chosen_replicate[best][0])]
        picks = {"TwINFER": radar_select(twinfer_score, n, k, False), best: radar_select(beeline_score, n, k, True)}
        for name in picks:
            r, f1_table = chosen_replicate[name]
            f1 = f1_of(picks[name], truth, k)
            assert abs(f1 - f1_table) < 1e-9, (name, r, f1, f1_table)
            print(f"{name}: replicate {r} (best top-k F1 {f1_table:.3f}; recomputed here {f1:.3f})")
    signed_w = {best: beeline_signed}    # signed weights per method
    CO = "SPEARMAN"
    if args.grid:
        assert best != CO, "the best other method is co-expression itself; use --beeline_method"
        cbl, cbs = [], []
        for r in replicates:
            e = pd.read_csv(Path(args.beeline_folder) / args.set / args.network / f"replicate{r}" / CO / "rankedEdges.csv", sep="\t")
            e = e[e.Gene1 != e.Gene2]
            idx = pd.MultiIndex.from_arrays([e.Gene1.str[5:].astype(int) - 1, e.Gene2.str[5:].astype(int) - 1])
            cbl.append(pd.Series(e.EdgeWeight.abs().to_numpy(), index=idx)); cbs.append(pd.Series(e.EdgeWeight.to_numpy(), index=idx))
        if args.replicate == "best_f1":
            sub = all_replicates[all_replicates.method == CO].sort_values("replicate")
            cr, cf = int(sub.loc[sub.topk_f1.idxmax(), "replicate"]), float(sub.topk_f1.max())
            co_score, signed_w[CO] = cbl[replicates.index(cr)].groupby(level=[0, 1]).max(), cbs[replicates.index(cr)]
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
        fig, axes = plt.subplots(1, 3, figsize=(230 / 72, 100 / 72))               # 230 pt wide
    draw(axes[0], matrix_off, "ground truth", pos=layout)
    twinfer_name = r"TwINFER $z(|\hat{\rho}^{\dagger}| - |\hat{\rho}_{s}|)$"
    names = {"TwINFER": twinfer_name, best: f"{CHOSEN_LABEL.get(best, best)}" if args.beeline_method else f"{LABEL.get(best, best)} \n(best other method)"}
    names[CO] = "co-expression"
    rows = []
    for ax, method in zip(axes[1:], ([CO] if args.grid else []) + ["TwINFER", best]):
        chosen = picks[method]
        edges = [(s, t, OK, "-") if (s, t) in truth else (s, t, WRONG, WRONG_STYLE) for (s, t) in sorted(chosen)] + [
            (s, t, MISSED, MISSED_STYLE) for (s, t) in truth if (s, t) not in chosen
        ]
        missed = [e for e in truth if e not in chosen]
        signs = {e: truth[e] for e in missed}                                     # missed edges: the true sign
        if method == "TwINFER":                                                    # correct edges: the sign of rho_dag
            signs.update({(s, t): (1 if rho_dag[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
        if method in SIGNED_BEELINE:
            w = signed_w[method].groupby(level=[0, 1]).mean()
            signs.update({(s, t): (1 if w[(s, t)] >= 0 else -1) for (s, t) in chosen if (s, t) in truth})
            found = [e for e in chosen if e in truth]
            print(f"{method} sign of the weight matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
        draw(ax, matrix_off, names[method], edges, signs, pos=layout)
        if method == "TwINFER":
            found = [e for e in chosen if e in truth]
            print(f"TwINFER sign of rho_dag matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly found edges")
        hit = sum(1 for e in chosen if e in truth)
        print(f"{method}: {len(chosen)} edges drawn, {hit} of {k} true edges found, {len(chosen) - hit} wrong")
    for s in range(n):
        for t in range(n):
            if s != t:
                rows.append(
                    dict(
                        source=f"gene_{s + 1}",
                        target=f"gene_{t + 1}",
                        true_edge=(s, t) in truth,
                        sign=truth.get((s, t), 0),
                        twinfer_score=twinfer_score.get((s, t), np.nan),
                        twinfer_selected=(s, t) in picks["TwINFER"],
                        twinfer_rho_dag=rho_dag.get((s, t), np.nan),
                        beeline_method=best,
                        beeline_score=beeline_score.get((s, t), np.nan),
                        beeline_selected=(s, t) in picks[best],
                    )
                )
                if args.grid:
                    rows[-1].update(coexpression_score=co_score.get((s, t), np.nan), coexpression_selected=(s, t) in picks[CO])
    pd.DataFrame(rows).to_csv(Path(args.plot_data) / f"synthetic_inferred_network_{args.network}{suffix}.csv", index=False)
    if args.grid:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.05, hspace=0.12)
    else:
        fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.03)
    for artist in fig.findobj():                                       # no clipping masks, so the PDF is easy to edit
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "inferred_networks" / "directed"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"synthetic_inferred_network_{args.network}{suffix}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


# %% Main
if __name__ == "__main__":
    main()
