"""Pool the replicates of nonedge_correlated_pairs.py: every (set, network, gene pair) is ONE pair (the 10 replicates simulate the same network and are not separate edges).

Pair-level calls from the per-replicate table <plot_data>/nonedge_correlated_allpairs_<set>[_oneclone].csv (all pairs of every run with spearman_p, edge, class, scenario, in_topk_<method>):
  correlated   Spearman p < alpha in at least half of the replicates (--majority, default 0.5)
  in top-k     the pair is in the method's top-k in at least half of the replicates
  scenario     the most frequent scenario over the replicates (ties: the lower number)
Outputs (in <plot_data>, suffix _pooled[_oneclone]):
  nonedge_correlated_pooled_pairs_<set>.csv           one row per pair, fractions over replicates
  nonedge_correlated_pooled_summary_<set>.txt          counts: class x scenario, class x method top-k, scenario 2/3 only, TwINFER top-k by scenario (edges vs non-edges)
Usage   : source env.sh; python nonedge_correlated_pooled.py [--one_per_clone]
"""
# %% Imports
import argparse

import numpy as np
import pandas as pd

from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE

# %% Settings
M = ["TwINFER", "GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]


# %% Functions
def pool(d, majority):
    """Pool the replicates per pair: fraction of replicates in which the pair is correlated and in each top-k, modal scenario; a pair counts as correlated when the fraction reaches ``majority``."""
    d = d.copy()
    d["correlated"] = d.correlated.astype(float)
    keys = ["set", "network", "gene_1", "gene_2"]
    agg = {"correlated": "mean", "edge": "first", "motif": "first", "class": "first", "rep": "nunique", "spearman_rho": "mean"}
    for m in M:
        d[f"in_topk_{m}"] = d[f"in_topk_{m}"].astype(float)
        agg[f"in_topk_{m}"] = "mean"
    p = d.groupby(keys).agg(agg).reset_index().rename(columns={"correlated": "frac_correlated", "rep": "n_reps"})
    p["scenario"] = d.groupby(keys).scenario.agg(lambda s: s.value_counts().sort_index().idxmax()).values
    p["frac_scenario_modal"] = d.groupby(keys).scenario.agg(lambda s: s.value_counts(normalize=True).max()).values
    p["correlated"] = p.frac_correlated >= majority
    for m in M:
        p[f"topk_{m}"] = p[f"in_topk_{m}"] >= majority
    return p


def main():
    """Command line entry point of the script: pool the replicates of nonedge_correlated_pairs.py: every (set, network, gene pair) is ONE pair (the 10 replicates simulate the same network and are not separate edges)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--one_per_clone", action="store_true")
    ap.add_argument("--majority", type=float, default=0.5)
    args = ap.parse_args()
    sfx = "_oneclone" if args.one_per_clone else ""
    for name, folder in (("real", "real_network"), ("synthetic", "synthetic_network")):
        pd_dir = FIGURE / folder / "plot_data"
        p = pool(pd.read_csv(pd_dir / f"nonedge_correlated_allpairs_{name}{sfx}.csv"), args.majority)
        p.to_csv(pd_dir / f"nonedge_correlated_pooled_pairs_{name}{sfx}.csv", index=False)
        ne = p[~p.edge]
        c = ne[ne.correlated]
        out = [f"{name}{sfx}: {len(p)} pairs ({int(p.edge.sum())} edges, {len(ne)} non-edges); correlated non-edges {len(c)} ({len(c) / len(ne):.0%}); correlated edges {int(p[p.edge].correlated.sum())}/{int(p.edge.sum())}",
               "", "correlated non-edges: class x scenario", pd.crosstab(c["class"], c.scenario, margins=True).to_string()]
        def by_method(x):
            """Text table of the top-k counts of every method per pair class and in total."""
            s = x.groupby("class")[[f"topk_{m}" for m in M]].sum().astype(int)
            s.loc["all"] = s.sum()
            s["n"] = x.groupby("class").size().reindex(s.index[:-1]).tolist() + [len(x)]
            s.columns = M + ["n"]
            return s.to_string()
        out += ["", "correlated non-edges in the top-k of each method: class x method", by_method(c)]
        c23 = c[c.scenario.isin([2, 3])]
        out += ["", "same, only the correlated non-edges of scenario 2/3", by_method(c23)]
        out += ["", "pairs in the TwINFER top-k, by scenario: edge / non-edge / correlated non-edge", ]
        t = p[p.topk_TwINFER]
        tab = pd.DataFrame({"edges": t[t.edge].groupby("scenario").size(), "non-edges": t[~t.edge].groupby("scenario").size(),
                            "correlated non-edges": t[~t.edge & t.correlated].groupby("scenario").size()}).fillna(0).astype(int)
        tab.loc["all"] = tab.sum()
        tab["precision"] = (tab.edges / (tab.edges + tab["non-edges"])).round(3)
        out.append(tab.to_string())
        t23 = t[t.scenario.isin([2, 3])]
        out += ["", f"TwINFER top-k restricted to scenario 2/3: {len(t23)} pairs, {int(t23.edge.sum())} true edges (precision {t23.edge.mean():.3f}) of {int(t.edge.sum())} true edges in the full top-k (precision {t.edge.mean():.3f}); true edges in total {int(p.edge.sum())}"]
        txt = "\n".join(out)
        (pd_dir / f"nonedge_correlated_pooled_summary_{name}{sfx}.txt").write_text(txt)
        print(txt, "\n")


# %% Main
if __name__ == "__main__":
    main()
