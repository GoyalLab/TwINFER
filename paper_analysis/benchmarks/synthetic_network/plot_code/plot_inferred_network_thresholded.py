"""The network called by co-expression (Spearman, p-value cut-off) and by TwINFER (directed z-score cut-off), drawn next to the ground truth, for one synthetic network (12,000-clone set).

Separate from plot_inferred_network.py (which draws the top-k edges of each method): here every pair that passes a fixed significance cut-off is drawn, so the number of edges is not fixed to k.
One row of three panels, 230 pt wide, same circular order of the genes in all three (natural order g1 ... gn, as in the final 12k inferred-network figure); the same drawing settings as plot_inferred_network.py:
  ground truth   the directed edges of the connectivity matrix, drawn with the package's plot_grn (blue arrowhead = activation, red bar = repression); self-loops are drawn in this panel only (not scored)
  co-expression  every gene pair with a Spearman correlation p-value < P_CUTOFF over the cells at 20 h (BEELINE input of scheme t20_all: the 24,000 cells of the 12,000 twin pairs at 20 h).
                 Spearman gives no direction, so the pairs are drawn as plain lines (undirected): black = a pair with a true edge in either direction, red dotted = a pair with no true edge,
                 grey dashed = a true pair that was not called.
  TwINFER        every ordered pair X -> Y with the directed z-score z_rho_dag_minus_rho_s (z of |rho_cross| - |rho_s| in the direction X -> Y, package variance) > Z_CUTOFF (one-sided).
                 black arrow = a true edge in the right direction, red dotted arrow = a wrong edge (not in the ground truth, or the true edge in the opposite direction), grey dashed = a true edge not called.
                 The correct edges carry the sign of rho_cross in that direction (arrowhead = positive, bar = negative); missed edges carry the true sign.
Replicate: each method panel shows ONE simulation replicate, the one where that method's calls have the highest F1 (directed F1 for TwINFER, pair F1 for co-expression; ties: the lowest replicate number).
SIM_REP = an integer uses that replicate for both panels instead. The F1 of every replicate is printed.

Settings: the SETTINGS block below (network, cut-offs, paths, replicate rule); no command-line options.
Inputs  : <input_folder>/<set>/<network>.txt                                                    (connectivity matrix, rows = regulators)
          <analysis_data>/twinfer_scores/directed/<set>/<network>_rep<k>.csv                     (run_twinfer.py, scheme directed: z_rho_dag_minus_rho_s_12 / _21)
          <beeline_input>/t20_all/<set>/<network>/simrep<k>/ExpressionData.csv                   (rows = genes, columns = cells at 20 h)
Outputs : <plot_data>/synthetic_inferred_network_<network>_thresholded.csv   (every ordered pair: truth, TwINFER z and call, Spearman rho, p and call, the replicate of each panel)
          <plot_data>/synthetic_inferred_network_<network>_thresholded_f1_by_replicate.csv   (F1, precision, recall, number of calls of each method in every replicate)
          <output>/inferred_networks/directed/synthetic_inferred_network_<network>_thresholded.pdf
Usage   : source env.sh; python plot_inferred_network_thresholded.py
Requires: numpy, pandas, scipy, matplotlib, twinfer
"""
# %% Imports
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import spearmanr
import twinfer
from twinfer.plotting.network_plots import plot_grn
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SETTINGS = dict(
    network="grn_n6_e6_c3_a0_pos50_rep0",                       # topology replicate rep0 (rep0 and rep2 tie on TwINFER directed top-k F1; rep0 has the cleaner layout)
    set="cycle_chain_autoreg_networks",
    p_cutoff=0.01,                                             # co-expression: Spearman p-value < p_cutoff
    z_cutoff=1.96,                                             # TwINFER: directed z-score > z_cutoff (two-sided 5 % cut-off; only a positive z supports the direction)
    sim_rep="best_f1",                                         # "best_f1" (each panel its own best replicate) or an integer (that replicate in both panels)
    input_folder=FIGURE / "input_folder",
    analysis_data=FIGURE / "analysis_data_12k_clones",
    beeline_input=FIGURE / "simulation_data" / "beeline_input_12k_clones",
    plot_data=FIGURE / "plot_data_12k_clones",
    output=ROOT / "final_plots" / "benchmarks" / "synthetic_network",
    edge_linewidth=0.5,                                        # pt, every edge of every panel (as the final 12k inferred-network figure)
)
SPACING = dict(terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)
OK, WRONG, MISSED = "#111111", "#8d2c2d", "#999999"
MISSED_STYLE = (0, (4, 3))
WRONG_STYLE = ":"

FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"})
plt.rcParams["lines.scale_dashes"] = False                         # dash / dot lengths in absolute points: with thin edges the scaled pattern (0.25 pt dots) looks solid


# %% Functions
def grn_kwargs(n, pos):
    """Drawing settings shared by every panel (those of plot_inferred_network.py)."""
    return dict(**SPACING, node_labels=[f"$g_{{{i + 1}}}$" for i in range(n)], show_colorbar=False, fixed_pos=pos, font_size=5, label_font_size=6, node_radius=0.055, figsize=(11, 11),
                edge_linewidth=SETTINGS["edge_linewidth"], node_edge_width=0.5, label_distance=1.25, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, terminal_depth_step=0.0)


def title(ax, label):
    """Panel name above the panel (no figure title)."""
    ax.text(0.5, 1.03, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.0)


def scores(network, rep, n):
    """TwINFER directed z-score and signed rho_cross per ordered pair (source, target), and Spearman rho and p-value per unordered pair (i < j), of one simulation replicate."""
    z = pd.read_csv(SETTINGS["analysis_data"] / "twinfer_scores" / "directed" / SETTINGS["set"] / f"{network}_rep{rep}.csv")
    a, b = z.gene_1.str[5:].astype(int) - 1, z.gene_2.str[5:].astype(int) - 1
    tw_z, tw_rho = {}, {}
    for s, t, z12, z21, r12, r21 in zip(a, b, z.z_rho_dag_minus_rho_s_12, z.z_rho_dag_minus_rho_s_21, z.rho_cross_12, z.rho_cross_21):
        tw_z[(s, t)], tw_z[(t, s)] = z12, z21                    # _12: gene_1 -> gene_2, _21: gene_2 -> gene_1
        tw_rho[(s, t)], tw_rho[(t, s)] = r12, r21
    expr = pd.read_csv(SETTINGS["beeline_input"] / "t20_all" / SETTINGS["set"] / network / f"simrep{rep}" / "ExpressionData.csv", index_col=0)
    expr = expr.loc[[f"gene_{i + 1}" for i in range(n)]].to_numpy(dtype=float)
    sp = {}
    for i in range(n):
        for j in range(i + 1, n):
            rho, p = spearmanr(expr[i], expr[j])
            sp[(i, j)] = (float(rho), float(p))
    return tw_z, tw_rho, sp


def f1(called, truth):
    """F1, precision and recall of a called edge set against the true edge set."""
    hit = len(set(called) & set(truth))
    precision = hit / len(called) if called else 0.0
    recall = hit / len(truth) if truth else 0.0
    return (2 * precision * recall / (precision + recall) if hit else 0.0), precision, recall


def main():
    """Command line entry point of the script: co-expression (Spearman p < cut-off) and TwINFER (directed z > cut-off) calls of one synthetic network, next to the ground truth."""
    network = SETTINGS["network"]
    matrix = pd.read_csv(SETTINGS["input_folder"] / SETTINGS["set"] / f"{network}.txt", header=None).to_numpy().astype(float)
    n = len(matrix)
    truth = {(i, j): int(np.sign(matrix[i, j])) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0}
    true_pairs = {tuple(sorted(e)) for e in truth}
    angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n, endpoint=False)      # natural order g1 ... gn, as --natural_order of plot_inferred_network.py
    pos = {g: np.array([0.5 + 0.36 * np.cos(angles[g]), 0.5 + 0.36 * np.sin(angles[g])]) for g in range(n)}
    reps = sorted(int(re.search(r"_rep(\d+)\.csv$", f.name).group(1)) for f in (SETTINGS["analysis_data"] / "twinfer_scores" / "directed" / SETTINGS["set"]).glob(f"{network}_rep*.csv"))

    # calls and F1 of both methods in every replicate
    per_rep, rows = {}, []
    for r in reps:
        tw_z, tw_rho, sp = scores(network, r, n)
        tw_called = {e for e, v in tw_z.items() if np.isfinite(v) and v > SETTINGS["z_cutoff"]}
        co_called = {e for e, (rho, p) in sp.items() if p < SETTINGS["p_cutoff"]}
        per_rep[r] = dict(tw_z=tw_z, tw_rho=tw_rho, sp=sp, tw_called=tw_called, co_called=co_called)
        for method, called, ref in (("TwINFER", tw_called, truth), ("co-expression", co_called, true_pairs)):
            score, precision, recall = f1(called, ref)
            rows.append(dict(network=network, sim_rep=r, method=method, n_called=len(called), n_true=len(ref), n_correct=len(set(called) & set(ref)), precision=precision, recall=recall, f1=score))
    table = pd.DataFrame(rows)
    table.to_csv(SETTINGS["plot_data"] / f"synthetic_inferred_network_{network}_thresholded_f1_by_replicate.csv", index=False)
    print(table.pivot(index="sim_rep", columns="method", values=["f1", "n_called"]).round(3).to_string())
    if SETTINGS["sim_rep"] == "best_f1":
        chosen = {m: int(table[table.method == m].sort_values(["f1", "sim_rep"], ascending=[False, True]).sim_rep.iloc[0]) for m in ("TwINFER", "co-expression")}
    else:
        chosen = {"TwINFER": int(SETTINGS["sim_rep"]), "co-expression": int(SETTINGS["sim_rep"])}

    fig, axes = plt.subplots(1, 3, figsize=(230 / 72, 100 / 72))                 # exactly 230 pt wide, one row; all text in real points
    plot_grn(matrix, ax=axes[0], **grn_kwargs(n, pos))
    title(axes[0], "ground truth\n")                                         # empty second line: same height as the two-line panel names

    # co-expression: undirected pairs
    co = per_rep[chosen["co-expression"]]
    edges = [(i, j, OK if (i, j) in true_pairs else WRONG, "-" if (i, j) in true_pairs else WRONG_STYLE) for (i, j) in sorted(co["co_called"])]
    edges += [(i, j, MISSED, MISSED_STYLE) for (i, j) in sorted(true_pairs) if (i, j) not in co["co_called"]]
    m = np.zeros((n, n))
    for i, j, _, _ in edges:
        m[i, j] = 1.0
    plot_grn(m, ax=axes[1], **grn_kwargs(n, pos), undirected_edges={(i, j) for i, j, _, _ in edges}, edge_colors={(i, j): c for i, j, c, _ in edges},
             edge_styles={(i, j): st for i, j, _, st in edges if st != "-"})
    title(axes[1], f"co-expression\n(Spearman $p$ < {SETTINGS['p_cutoff']:g})")

    # TwINFER: directed edges
    tw = per_rep[chosen["TwINFER"]]
    edges = [(s, t, OK if (s, t) in truth else WRONG, "-" if (s, t) in truth else WRONG_STYLE) for (s, t) in sorted(tw["tw_called"])]
    edges += [(s, t, MISSED, MISSED_STYLE) for (s, t) in sorted(truth) if (s, t) not in tw["tw_called"]]
    signs = {e: truth[e] for e in truth if e not in tw["tw_called"]}                                       # missed edges: the true sign
    signs.update({e: (1 if tw["tw_rho"][e] >= 0 else -1) for e in tw["tw_called"] if e in truth})          # correct edges: the sign of rho_cross in that direction
    m = np.zeros((n, n))
    for s, t, _, _ in edges:
        m[s, t] = 1.0
    plot_grn(m, ax=axes[2], **grn_kwargs(n, pos), edge_colors={(s, t): c for s, t, c, _ in edges}, edge_signs=signs, edge_styles={(s, t): st for s, t, _, st in edges if st != "-"})
    title(axes[2], f"TwINFER\n($z$ > {SETTINGS['z_cutoff']:g})")

    for method in ("co-expression", "TwINFER"):
        row = table[(table.method == method) & (table.sim_rep == chosen[method])].iloc[0]
        print(f"{method}: replicate {chosen[method]}, {row.n_called} called, {row.n_correct} of {row.n_true} true found, {row.n_called - row.n_correct} wrong, F1 {row.f1:.3f}")
    found = [e for e in tw["tw_called"] if e in truth]
    print(f"TwINFER sign of rho_cross matches the true sign on {sum(signs[e] == truth[e] for e in found)} of {len(found)} correctly called edges")

    # plot data: every ordered pair, the values behind both panels
    out = []
    for s in range(n):
        for t in range(n):
            if s != t:
                rho, p = co["sp"][tuple(sorted((s, t)))]
                out.append(dict(source=f"gene_{s + 1}", target=f"gene_{t + 1}", true_edge=(s, t) in truth, true_sign=truth.get((s, t), 0), true_pair=tuple(sorted((s, t))) in true_pairs,
                                twinfer_sim_rep=chosen["TwINFER"], twinfer_z=tw["tw_z"][(s, t)], twinfer_rho_cross=tw["tw_rho"][(s, t)], twinfer_called=(s, t) in tw["tw_called"],
                                coexpression_sim_rep=chosen["co-expression"], spearman_rho=rho, spearman_p=p, coexpression_called=tuple(sorted((s, t))) in co["co_called"]))
    pd.DataFrame(out).to_csv(SETTINGS["plot_data"] / f"synthetic_inferred_network_{network}_thresholded.csv", index=False)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.01, wspace=0.03)
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = SETTINGS["output"] / "inferred_networks" / "directed"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"synthetic_inferred_network_{network}_thresholded.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


# %% Main
if __name__ == "__main__":
    main()
