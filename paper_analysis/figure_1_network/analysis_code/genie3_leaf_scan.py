"""GENIE3 node-size (min_samples_leaf) scan on the 14-gene figure-1 network, all replicates.

New script. Why: BEELINE's GENIE3 (arboreto genie3: 1,000 trees, max_features = sqrt, no other setting, i.e. scikit-learn defaults: bootstrap, no depth limit, min_samples_leaf = 1) ranks the true edges of this network
below chance (AUPRC x base rate ~0.6); this scan shows how the result depends on the minimum number of cells per leaf. Same model as arboreto GENIE3 (RandomForestRegressor per target gene on the other 13 genes,
importance = feature_importances_, ranked over all ordered pairs), only min_samples_leaf varies.
Data sets, per replicate:
  A  6,000 cells that are not sisters: one cell of 6,000 randomly drawn clones (RandomState(replicate)) from the 20 h cells of the t20_all BEELINE input (24,000 cells = both sisters of 12,000 clones)
  B  the BEELINE input actually used, t1_t20 (24,000 cells; 1 h and 20 h, twin pairs and cross clones)
Metrics (directed truth: 13 edges of the matrix; ordered pairs ranked by importance): mean rank of the true edges (of 182; random 91.5), true edges in the top 13, AUPRC x base rate (1 = chance), and precision / recall / F1
of the k highest-importance ordered pairs with k = number of directed TwINFER calls of that replicate (as top_k_table.py). Row "BEELINE" (set B): the GENIE3 rankedEdges.csv of the BEELINE run, for comparison with leaf 1.
Outputs : <plot_data>/genie3_leaf_scan_replicates.csv (set, replicate, min_samples_leaf, metrics), genie3_leaf_scan_summary.csv and genie3_leaf_scan_table.txt (mean and sd over the replicates)
Usage   : python genie3_leaf_scan.py [--trees 1000] [--leaves 1 2 5 10 20 50 100 200 500] [--replicates 0 ... 9] [--jobs 10] [--output_suffix X]   (one process per replicate; each forest uses one core)
"""
# %% Imports
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from top_k_table import metrics, top_k

# %% Settings
HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "analysis_settings.json"))
MATRIX = pd.read_csv(S["matrix"], header=None).to_numpy()
N = len(MATRIX)
GENES = [f"gene_{i + 1}" for i in range(N)]
ORDERED = [(a, b) for a in range(N) for b in range(N) if a != b]
TRUE = {(i, j) for i in range(N) for j in range(N) if i != j and MATRIX[i, j] != 0}
LABELS = [int(p in TRUE) for p in ORDERED]
ARGS = None


# %% Functions
def load(scheme, replicate):
    """(cells x genes matrix, clone id of every cell) of the BEELINE input of a scheme."""
    E = pd.read_csv(Path(S["beeline_input"]) / scheme / "figure_1_network" / f"simrep{replicate}" / "ExpressionData.csv", index_col=0)
    return E.T.to_numpy(float), E.columns.to_series().str.extract(r"cell(\d+)_t(\d+)").astype(int)[0].to_numpy()


def importance_scores(X, leaf, trees, seed):
    """Importance of every ordered pair (regulator, target) from a random forest per target on the other genes (arboreto GENIE3 settings, min_samples_leaf = leaf)."""
    w = {}
    for j in range(N):
        idx = [i for i in range(N) if i != j]
        rf = RandomForestRegressor(n_estimators=trees, max_features="sqrt", min_samples_leaf=leaf, n_jobs=1, random_state=seed).fit(X[:, idx], X[:, j])
        w.update({(i, j): v for i, v in zip(idx, rf.feature_importances_)})
    return np.array([w[p] for p in ORDERED])


def row(scores, k):
    """Metrics of a score vector over the ordered pairs: mean rank of the true edges, true edges in the top 13, and the top-k metrics."""
    if np.ptp(scores) == 0:        # all importances equal (a leaf size so large that no tree can split): no ranking; sklearn would give a spurious AUPRC (all tied) -> NaN, skipped by the means
        return dict(precision=np.nan, recall=np.nan, f1=np.nan, n_selected=0, n_true=int(sum(LABELS)), tp=0, auprc_x=np.nan, mean_rank_true=np.nan, true_in_top13=np.nan)
    ranks = pd.Series(scores).rank(ascending=False).to_numpy()
    out = metrics(LABELS, scores, top_k(scores, k))
    out.update(mean_rank_true=float(ranks[np.array(LABELS, bool)].mean()), true_in_top13=int(np.array(LABELS)[np.argsort(-scores, kind="stable")[:13]].sum()))
    return out


def scan_replicate(replicate):
    """All sets and leaf sizes of one replicate."""
    k = int(pd.read_csv(Path(S["analysis_data"]) / "twinfer_scores" / "calls" / f"figure_1_network_rep{replicate}.csv").directed.sum())
    XA, cid = load("t20_all", replicate)
    rng = np.random.RandomState(replicate)
    XA = XA[rng.choice(np.where(cid < 12000)[0], 6000, replace=False)]   # cells i and i + 12000 are sisters: cid < 12000 = one sister per clone
    XB, _ = load("t1_t20", replicate)
    rows = []
    for leaf in ARGS.leaves:
        for name, X in (("A", XA), ("B", XB)):
            rows.append(dict(set=name, replicate=replicate, min_samples_leaf=leaf, k=k, **row(importance_scores(X, leaf, ARGS.trees, replicate), k)))
        print("done replicate", replicate, "leaf", leaf, flush=True)
    e = pd.read_csv(Path(S["analysis_data"]) / "beeline_output" / "t1_t20" / "figure_1_network" / f"simrep{replicate}" / "GENIE3" / "rankedEdges.csv", sep="\t")
    w = e.groupby(["Gene1", "Gene2"]).EdgeWeight.max()
    scores = np.array([w.get((GENES[a], GENES[b]), 0.0) for a, b in ORDERED])
    rows.append(dict(set="BEELINE", replicate=replicate, min_samples_leaf=1, k=k, **row(scores, k)))
    return rows


def main():
    """Run the scan on all replicates and write the tables."""
    global ARGS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--trees", type=int, default=1000)
    p.add_argument("--leaves", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100, 200, 500])
    p.add_argument("--replicates", type=int, nargs="+", default=S["replicates"])
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--output_suffix", default="")
    ARGS = p.parse_args()
    with mp.Pool(min(ARGS.jobs, len(ARGS.replicates))) as pool:
        rows = [r for part in pool.imap_unordered(scan_replicate, ARGS.replicates) for r in part]
    table = pd.DataFrame(rows).sort_values(["set", "min_samples_leaf", "replicate"])
    out = Path(S["analysis_data"]).parent / "plot_data"
    out.mkdir(exist_ok=True)
    table.to_csv(out / f"genie3_leaf_scan_replicates{ARGS.output_suffix}.csv", index=False)
    cols = ["mean_rank_true", "true_in_top13", "auprc_x", "precision", "recall", "f1"]
    g = table.groupby(["set", "min_samples_leaf"], sort=False)[cols]
    summary = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_sd")], axis=1).reset_index()
    summary.to_csv(out / f"genie3_leaf_scan_summary{ARGS.output_suffix}.csv", index=False)
    text = f"GENIE3 leaf-size scan, {table.replicate.nunique()} replicates, {ARGS.trees} trees; mean (sd). Truth 13 directed edges, 182 ordered pairs (random: mean rank 91.5, AUPRC x base rate 1.0); P/R/F1 at k = number of directed TwINFER calls\n"
    for name, title in (("A", "A: 6,000 non-sister cells, 20 h"), ("B", "B: BEELINE input (24,000 cells, 1 h + 20 h)"), ("BEELINE", "BEELINE GENIE3 output (leaf 1, arboreto)")):
        part = summary[summary.set == name]
        lines = [f"{int(r.min_samples_leaf):>5d}  rank {r.mean_rank_true_mean:6.1f} ({r.mean_rank_true_sd:4.1f})  top-13 {r.true_in_top13_mean:4.1f} ({r.true_in_top13_sd:3.1f})  AUPRCx {r.auprc_x_mean:5.2f} ({r.auprc_x_sd:4.2f})  P {r.precision_mean:4.2f}  R {r.recall_mean:4.2f}  F1 {r.f1_mean:4.2f} ({r.f1_sd:4.2f})" for r in part.itertuples()]
        text += f"\n{title}\nleaf\n" + "\n".join(lines) + "\n"
    (out / f"genie3_leaf_scan_table{ARGS.output_suffix}.txt").write_text(text)
    print(text)


# %% Main
if __name__ == "__main__":
    main()
