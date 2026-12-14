"""Gene pairs WITHOUT a ground-truth edge that are nevertheless correlated (Spearman, p < 0.01): which class are they, which TwINFER scenario do they get, and do the methods rank them in their top-k?

Per run (network x replicate; one time point, 20 h, all cells = the undirected one-time-point runs of the radar plots, scheme t20_all / design same_time):
  correlated   Spearman rho of the two genes over the cells of the BEELINE input ExpressionData.csv (same cells and same rho as the SPEARMAN baseline), two-sided p from t = rho sqrt((n-2)/(1-rho^2)); p < --alpha (default 0.01), no multiple-testing correction
  non-edge     no edge in either direction in the ground truth (self-loops ignored)
  class        motif of classify_pair_motifs.py:  fan-out = share a regulator;  cascade = "two steps apart" (one gene regulates a regulator of the other);  other = fan-in (shared target) + unconnected
  scenario     inferred TwINFER scenario 1-4 of classify_states_and_scenarios.py (1 nothing, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity), column `scenario` of pair_groups
  top-k        k = number of true undirected edges of the network; method score of a pair = max |weight| of its two directions; TwINFER = |z_rho_Delta| (as the unsigned undirected axis of plot_radar_metric_means.py);
               ties with the k-th score are kept. "in top-k" = the non-edge pair is among the k pairs the method calls edges (a false positive caused by a correlated non-edge).
Inputs  : <plot_data>/{real_pair_groups_n12000,synthetic_pair_groups}.csv; BEELINE inputs/outputs as in compute_spearman_baseline.py (runs_real / runs_synthetic)
Outputs : <plot_data>/nonedge_correlated_pairs_{real,synthetic}.csv  (one row per correlated non-edge pair and run, with in_topk_<method> flags),
          nonedge_correlated_summary_{real,synthetic}.csv  (counts by class x scenario and by class x method)
Usage   : source env.sh; python nonedge_correlated_pairs.py [--set synthetic|real|both] [--alpha 0.01]
"""
# %% Imports
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, runs_real, runs_synthetic

# %% Settings
METHODS = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
CLASS = {"fan-out": "fan-out", "two steps apart": "cascade"}


# %% Functions
def spearman_p(expr, one_per_clone=False):
    """Spearman correlation and its two-sided p-value for every gene pair (optionally one cell per clone); returns gene names, correlations and p-values."""
    data = pd.read_csv(expr, header=0, index_col=0)
    if one_per_clone:                                                         # columns are sorted by clone, then sister (build_t20_all_cells*.py): keep the first sister of every clone -> independent cells
        assert data.shape[1] % 2 == 0
        data = data.iloc[:, ::2]
    r = np.corrcoef(data.rank(axis=1, method="average").to_numpy(float))
    n = data.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
    return list(data.index), r, 2 * stats.t.sf(np.abs(t), n - 2)


def topk_pairs(score, k):
    """set of pairs whose score >= the k-th largest (ties kept); score = {pair: value}."""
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


def run_table(groups, key, expr, out, alpha, one_per_clone=False):
    """rows of the correlated non-edge pairs of one run (groups: the pair_groups rows of this run, key: dict of its identifiers)."""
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
    g["class"] = g.motif.map(CLASS).fillna("other")
    gp = [frozenset(x) for x in zip(g.gene_1, g.gene_2)]
    for m, t in tops.items():
        g[f"in_topk_{m}"] = [(q in t) if t is not None else np.nan for q in gp]
    sel = g[g.correlated & ~g.edge].copy()
    pair = [frozenset(x) for x in zip(sel.gene_1, sel.gene_2)]
    for m, t in tops.items():
        sel[f"in_topk_{m}"] = [(q in t) if t is not None else np.nan for q in pair]
    sel["class"] = sel.motif.map(CLASS).fillna("other")
    return sel, g


def main():
    """Command line entry point of the script: gene pairs WITHOUT a ground-truth edge that are nevertheless correlated (Spearman, p < 0.01): which class are they, which TwINFER scenario do they get, and do the methods rank them in their top-k?"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--one_per_clone", action="store_true", help="Spearman on one cell per clone (the first sister): independent cells; outputs get the suffix _oneclone")
    ap.add_argument("--synthetic_inputs", default=None, help="BEELINE inputs <scheme>/<set>/<network>/simrep<k>/ (default as compute_spearman_baseline.py)")
    ap.add_argument("--synthetic_analysis_data", default=None, help="folder with beeline_output/ (default as compute_spearman_baseline.py)")
    ap.add_argument("--synthetic_plot_data", default=None, help="folder of synthetic_pair_groups.csv and the outputs (default <final_figure_data>/benchmarks/synthetic_network/plot_data)")
    args = ap.parse_args()
    from functools import partial
    syn_kw = {k: Path(v) for k, v in (("inputs", args.synthetic_inputs), ("base", args.synthetic_analysis_data)) if v}
    runs_syn = partial(runs_synthetic, **syn_kw) if syn_kw else runs_synthetic
    syn_groups = (Path(args.synthetic_plot_data) if args.synthetic_plot_data else FIGURE / "synthetic_network" / "plot_data") / "synthetic_pair_groups.csv"
    for name, runs, groups_csv in (("synthetic", runs_syn, syn_groups),
                                   ("real", runs_real, FIGURE / "real_network" / "plot_data" / "real_pair_groups_n12000.csv")):
        if args.set not in (name, "both"):
            continue
        groups = pd.read_csv(groups_csv)
        by_run = {k: v for k, v in groups.groupby(["set", "network", "rep"])}
        rows, tested, missing, allp = [], [], 0, []
        sfx = '_oneclone' if args.one_per_clone else ''
        for expr, out in runs():
            parts = out.parts
            if name == "real":
                if out.parts[-3] != "same_time":
                    continue                                              # one-time-point runs only
                net, rep = out.parent.name, int(out.name.replace("simrep", ""))
                key = ("real", net, rep)
            else:
                if out.parts[-4] != "t20_all":
                    continue
                key = (out.parts[-3], out.parts[-2], int(out.name.replace("simrep", "")))
            if key not in by_run or not expr.exists():
                missing += 1
                continue
            sel, g = run_table(by_run[key], key, expr, out, args.alpha, args.one_per_clone)
            allp.append(g.assign(rep=key[2]))
            rows.append(sel)
            tested.append(dict(set=key[0], network=key[1], rep=key[2], n_pairs=len(g), n_edges=int(g.edge.sum()), n_correlated=int(g.correlated.sum()), n_correlated_edges=int((g.correlated & g.edge).sum()),
                               n_correlated_nonedges=len(sel)))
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
