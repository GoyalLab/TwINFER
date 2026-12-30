"""Gene pairs that are co-expressed without a true edge between them: which methods call them?

For every run of the same-time benchmark (20 h after the division) each gene pair gets
    correlated         Spearman correlation of the two genes with p < --alpha (no correction for testing many pairs)
    in_topk_<method>   the pair is among the k best pairs of the method, k = number of true pairs. Pairs tied with the k-th are kept.
                       TwINFER ranks by |z_rho_Delta|, the other methods by the larger |weight| of the two directions.
With --one_per_clone the correlation uses one cell per clone, so that the cells are independent.

Input
    <plot_data>/pair_scenarios.csv    written by pair_scenarios.py
    the expression tables and ranked edges of the other methods, as in compute_spearman_baseline.py
Output (in <plot_data>, with the ending _oneclone for --one_per_clone)
    nonedge_correlated_allpairs_<set>.csv    every pair of every run
    nonedge_correlated_pairs_<set>.csv       only the co-expressed pairs without a true edge
    nonedge_correlated_runs_<set>.csv        counts per run
Example
    source env.sh
    python3 nonedge_correlated_pairs.py --set real --one_per_clone
The synthetic networks are run with ../synthetic_network/analysis_code/run_analysis.py nonedge.
"""
# %% Imports
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, runs_real, runs_synthetic
from paper_analysis.benchmarks.analysis_code.tied_scores import tie_equal_scores

# %% Settings
METHODS = ["GENIE3", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]


# %% Functions
def spearman_p(expr, one_per_clone=False):
    """Spearman correlation and its two-sided p-value for every gene pair (optionally one cell per clone); returns gene names, correlations and p-values."""
    data = pd.read_csv(expr, header=0, index_col=0)
    if one_per_clone:                                                         # columns are sorted by clone, then sister: keep the first sister of every clone
        assert data.shape[1] % 2 == 0
        data = data.iloc[:, ::2]
    r = np.corrcoef(data.rank(axis=1, method="average").to_numpy(float))
    n = data.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
    return list(data.index), r, 2 * stats.t.sf(np.abs(t), n - 2)


def topk_pairs(score, k):
    """set of pairs whose score >= the k-th largest (ties kept); score = {pair: value}."""
    score = dict(zip(score, tie_equal_scores(list(score.values()))))
    ordered = sorted(score.values(), reverse=True)
    if not ordered:
        return set()
    kth = ordered[min(k, len(ordered)) - 1]
    return {p for p, v in score.items() if v >= kth}


def beeline_score(path):
    """Score of every undirected pair from a BEELINE ranked-edge file: the largest |EdgeWeight| of its two directions."""
    e = pd.read_csv(path, sep="\t")
    e = e[e.Gene1 != e.Gene2]
    s = {}
    for a, b, w in zip(e.Gene1, e.Gene2, e.EdgeWeight.fillna(0.0).abs()):
        p = frozenset((a, b))
        s[p] = max(s.get(p, 0.0), w)
    return s


def run_table(groups, expr, out, alpha, one_per_clone=False):
    """Correlated non-edge pairs and all pairs of one run (groups: the rows of this run in pair_scenarios.csv)."""
    genes, r, p = spearman_p(expr, one_per_clone)
    idx = {g: i for i, g in enumerate(genes)}
    g = groups.copy()
    i = g.gene_1.map(idx).to_numpy()
    j = g.gene_2.map(idx).to_numpy()
    g["spearman_rho"] = r[i, j]
    g["spearman_p"] = p[i, j]
    n_edges = int(g.edge.sum())
    z = {frozenset(x): abs(v) for x, v in zip(zip(g.gene_1, g.gene_2), g.z_rho_Delta) if np.isfinite(v)}
    tops = {"TwINFER": topk_pairs(z, n_edges)}
    for m in METHODS:
        f = out / m / "rankedEdges.csv"
        tops[m] = topk_pairs(beeline_score(f), n_edges) if f.exists() else None
    g["n_edges"] = n_edges
    g["n_pairs"] = len(g)
    g["correlated"] = g.spearman_p < alpha
    gp = [frozenset(x) for x in zip(g.gene_1, g.gene_2)]
    for m, t in tops.items():
        g[f"in_topk_{m}"] = [(q in t) if t is not None else np.nan for q in gp]
    sel = g[g.correlated & ~g.edge].copy()
    pair = [frozenset(x) for x in zip(sel.gene_1, sel.gene_2)]
    for m, t in tops.items():
        sel[f"in_topk_{m}"] = [(q in t) if t is not None else np.nan for q in pair]
    return sel, g


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument(
        "--one_per_clone", action="store_true", help="Spearman on one cell per clone (the first sister): independent cells; outputs get the suffix _oneclone"
    )
    ap.add_argument("--synthetic_inputs", default=None, help="BEELINE inputs <scheme>/<set>/<network>/replicate<k>/ (default as compute_spearman_baseline.py)")
    ap.add_argument("--synthetic_analysis_data", default=None, help="folder with beeline_output/ (default as compute_spearman_baseline.py)")
    ap.add_argument(
        "--synthetic_plot_data",
        default=None,
        help="folder of pair_scenarios.csv and the outputs (default <final_figure_data>/benchmarks/synthetic_network/plot_data)",
    )
    args = ap.parse_args()
    from functools import partial
    syn_kw = {k: Path(v) for k, v in (("inputs", args.synthetic_inputs), ("base", args.synthetic_analysis_data)) if v}
    runs_syn = partial(runs_synthetic, **syn_kw) if syn_kw else runs_synthetic
    syn_groups = (Path(args.synthetic_plot_data) if args.synthetic_plot_data else FIGURE / "synthetic_network" / "plot_data") / "pair_scenarios.csv"
    for name, runs, groups_csv in (("synthetic", runs_syn, syn_groups),
                                   ("real", runs_real, FIGURE / "real_network" / "plot_data" / "pair_scenarios.csv")):
        if args.set not in (name, "both"):
            continue
        groups = pd.read_csv(groups_csv)
        by_run = {k: v for k, v in groups.groupby(["set", "network", "replicate"])}
        rows, tested, missing, allp = [], [], 0, []
        sfx = '_oneclone' if args.one_per_clone else ''
        for expr, out in runs():
            if name == "real":
                if out.parts[-3] != "same_time":
                    continue                                              # one-time-point runs only
                net, replicate = out.parent.name, int(out.name.replace("replicate", ""))
                key = ("real", net, replicate)
            else:
                if out.parts[-4] != "t20_all":
                    continue
                key = (out.parts[-3], out.parts[-2], int(out.name.replace("replicate", "")))
            if key not in by_run or not expr.exists():
                missing += 1
                continue
            sel, g = run_table(by_run[key], expr, out, args.alpha, args.one_per_clone)
            allp.append(g.assign(replicate=key[2]))
            rows.append(sel)
            tested.append(
                dict(
                    set=key[0],
                    network=key[1],
                    replicate=key[2],
                    n_pairs=len(g),
                    n_edges=int(g.edge.sum()),
                    n_correlated=int(g.correlated.sum()),
                    n_correlated_edges=int((g.correlated & g.edge).sum()),
                    n_correlated_nonedges=len(sel),
                )
            )
        print(name, "runs", len(rows), "missing", missing)
        d = pd.concat(rows, ignore_index=True)
        plot_data = groups_csv.parent
        d.to_csv(plot_data / f"nonedge_correlated_pairs_{name}{sfx}.csv", index=False)
        pd.concat(allp, ignore_index=True).to_csv(plot_data / f"nonedge_correlated_allpairs_{name}{sfx}.csv", index=False)
        pd.DataFrame(tested).to_csv(plot_data / f"nonedge_correlated_runs_{name}{sfx}.csv", index=False)
        print(pd.DataFrame(tested)[["n_pairs", "n_edges", "n_correlated", "n_correlated_edges", "n_correlated_nonedges"]].sum().to_string())


# %% Main
if __name__ == "__main__":
    main()
