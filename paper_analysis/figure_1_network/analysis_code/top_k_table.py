"""Top-k table of the 14-gene figure-1 network: TwINFER calls vs the BEELINE methods (scheme t1_t20), 10 replicates of 12,000 clones.

New script. TwINFER = the package calls (run_figure_1_network_inference.py: pairs with |z_rho| > 1.96, scenario, direction by pair_directions, ranked by |z_dag| of the called direction).
k is set per replicate by the TwINFER calls; every BEELINE method then keeps its k highest-scoring edges (ties with the k-th score are all kept, as compute_metrics.py), so all methods call about the same number of edges.
  undirected : k = number of called gene pairs (directed or not); TwINFER = those pairs; BEELINE = the k pairs with the largest |EdgeWeight| (stronger direction of a pair); truth = the undirected pairs of the matrix
  directed   : k = number of called pairs WITH a direction (source -> target); TwINFER = those directed calls; BEELINE = the k ordered pairs with the largest |EdgeWeight| (the two directions of a symmetric method tie
               and both are kept); truth = the directed edges of the matrix (rows = regulators). Extra row "TwINFER z_rho_dag_minus_rho_s": the k ordered pairs with the largest z_rho_dag_minus_rho_s (z-score of |rho_dag| - |rho_s|, all pairs, not gated).
Metrics: precision, recall, F1 of the selected edges, n_selected, and AUPRC x base rate of the full ranking (1.0 = chance; TwINFER ranking = |z_dag| of the gated pairs, 0 for the rest; z_rho_dag_minus_rho_s = signed z_rho_dag_minus_rho_s).
Inputs : <analysis_data>/twinfer_scores/{calls,full_t1_t20}/figure_1_network_rep<k>.csv, <analysis_data>/beeline_output/t1_t20/figure_1_network/simrep<k>/<METHOD>/rankedEdges.csv, the connectivity matrix
Outputs: <plot_data>/top_k_replicates.csv (one row per replicate, mode, method), top_k_summary.csv (mean and sd over the replicates), top_k_table.txt (plain table)
Usage  : python top_k_table.py [settings.json]      (settings: analysis_settings.json)
"""
# %% Imports
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

# %% Settings
HERE = Path(__file__).resolve().parent
METHODS = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL", "PEARSON"]   # those with a ranking are used (SPEARMAN baseline not run here)


# %% Functions
def top_k(scores, k, nonneg=True):
    """Boolean mask of the k highest scores, ties with the k-th kept; with nonneg, scores <= 0 are never selected."""
    scores = np.asarray(scores, float)
    kth = np.sort(scores)[::-1][min(k, len(scores)) - 1]
    return (scores >= kth) & ((scores > 0) if nonneg else True)


def metrics(labels, scores, selected):
    """precision, recall, F1 of the selected edges and AUPRC x base rate of the ranking (labels 0/1)."""
    labels = np.asarray(labels, int)
    tp, n_sel, n_true = int((labels.astype(bool) & selected).sum()), int(selected.sum()), int(labels.sum())
    p, r = (tp / n_sel if n_sel else 0.0), tp / n_true
    precision, recall, _ = precision_recall_curve(labels, np.nan_to_num(scores, nan=-1e9))
    return dict(precision=p, recall=r, f1=(2 * p * r / (p + r) if p + r else 0.0), n_selected=n_sel, n_true=n_true, tp=tp, auprc_x=float(auc(recall, precision)) / labels.mean())


def main():
    """Build the top-k table (see the module docstring)."""
    s = json.load(open(sys.argv[1] if len(sys.argv) > 1 else HERE / "analysis_settings.json"))
    analysis, plot_data = Path(s["analysis_data"]), Path(s["analysis_data"]).parent / "plot_data"
    plot_data.mkdir(exist_ok=True)
    matrix = pd.read_csv(s["matrix"], header=None).to_numpy()
    n = len(matrix)
    genes = [f"gene_{i + 1}" for i in range(n)]
    ordered = [(a, b) for a in genes for b in genes if a != b]
    unordered = [frozenset(p) for i, a in enumerate(genes) for b in genes[i + 1:] for p in [(a, b)]]
    true_dir = {(genes[i], genes[j]) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0}
    true_und = {frozenset(e) for e in true_dir}
    y_dir, y_und = [int(p in true_dir) for p in ordered], [int(p in true_und) for p in unordered]
    rows = []
    for k_rep in s["replicates"]:
        calls = pd.read_csv(analysis / "twinfer_scores" / "calls" / f"figure_1_network_rep{k_rep}.csv")
        full = pd.read_csv(analysis / "twinfer_scores" / "full_t1_t20" / f"figure_1_network_rep{k_rep}.csv")
        full["gene_x"], full["gene_y"] = full.gene_x.str.replace("_mRNA", ""), full.gene_y.str.replace("_mRNA", "")
        base = dict(replicate=k_rep)
        # -- undirected: called pairs
        pairs_called = {frozenset((a, b)) for a, b in zip(calls.source, calls.target)}
        k_und = len(pairs_called)
        weight = calls.assign(pair=[frozenset(p) for p in zip(calls.source, calls.target)]).groupby("pair").z_dag.apply(lambda z: z.abs().max())
        tw_scores = np.array([weight.get(p, 0.0) for p in unordered])
        rows.append(dict(base, mode="undirected", method="TwINFER", k=k_und, **metrics(y_und, tw_scores, np.array([p in pairs_called for p in unordered]))))
        # -- directed: calls with a direction
        dcalls = calls[calls.directed]
        k_dir = len(dcalls)
        called = {(a, b) for a, b in zip(dcalls.source, dcalls.target)}
        lookup = dcalls.set_index(["source", "target"]).z_dag.abs().to_dict()
        tw_dir = np.array([lookup.get(p, 0.0) for p in ordered])
        rows.append(dict(base, mode="directed", method="TwINFER", k=k_dir, **metrics(y_dir, tw_dir, np.array([p in called for p in ordered]))))
        zdir = {**{(a, b): z for a, b, z in zip(full.gene_x, full.gene_y, full.z_rho_dag_minus_rho_s_xy)}, **{(b, a): z for a, b, z in zip(full.gene_x, full.gene_y, full.z_rho_dag_minus_rho_s_yx)}}
        z_scores = np.array([zdir[p] for p in ordered], float)
        rows.append(dict(base, mode="directed", method="TwINFER z_rho_dag_minus_rho_s", k=k_dir, **metrics(y_dir, z_scores, top_k(np.nan_to_num(z_scores, nan=-1e9), k_dir, nonneg=False))))
        # -- BEELINE methods, same k
        for method in METHODS:
            f = analysis / "beeline_output" / "t1_t20" / "figure_1_network" / f"simrep{k_rep}" / method / "rankedEdges.csv"
            if not f.exists():
                continue
            e = pd.read_csv(f, sep="\t")
            e = e[e.Gene1 != e.Gene2]
            w = pd.Series(e.EdgeWeight.abs().fillna(0.0).to_numpy(), index=pd.MultiIndex.from_arrays([e.Gene1, e.Gene2])).groupby(level=[0, 1]).max()
            sc_dir = np.array([w.get(p, 0.0) for p in ordered])
            rows.append(dict(base, mode="directed", method=method, k=k_dir, **metrics(y_dir, sc_dir, top_k(sc_dir, k_dir))))
            sc_und = np.array([max(w.get((a, b), 0.0), w.get((b, a), 0.0)) for a, b in (tuple(p) for p in unordered)])
            rows.append(dict(base, mode="undirected", method=method, k=k_und, **metrics(y_und, sc_und, top_k(sc_und, k_und))))
    table = pd.DataFrame(rows)
    table.to_csv(plot_data / "top_k_replicates.csv", index=False)
    cols = ["k", "n_selected", "tp", "precision", "recall", "f1", "auprc_x"]
    summary = table.groupby(["mode", "method"], sort=False)[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(plot_data / "top_k_summary.csv", index=False)
    text = []
    for mode in ("directed", "undirected"):
        part = table[table["mode"] == mode].groupby("method", sort=False)[cols].mean().round(3)
        sd = table[table["mode"] == mode].groupby("method", sort=False)[["precision", "recall", "f1"]].std().round(3)
        part["f1_sd"] = sd.f1
        text.append(f"{mode}  (mean over {table.replicate.nunique()} replicates; k = TwINFER calls; truth {int(table[table['mode'] == mode].n_true.iloc[0])} edges)\n" + part.to_string())
    open(plot_data / "top_k_table.txt", "w").write("\n\n".join(text) + "\n")
    print("\n\n".join(text))


# %% Main
if __name__ == "__main__":
    main()
