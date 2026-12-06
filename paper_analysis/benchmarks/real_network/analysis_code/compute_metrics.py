"""Score the edges inferred by TwINFER and by the BEELINE methods on the real-network rule-model simulations: AUPRC x base rate and top-k F1. Each network value is the mean over its 10 simulation replicates (12,000 clones).

Same scoring as paper_analysis/benchmarks/synthetic_network/analysis_code/compute_metrics.py. Two designs, scored differently:
  same_time   one time point (20 h), UNDIRECTED pairs. TwINFER ranks by |z_rho_Delta|; BEELINE by |EdgeWeight| of rankedEdges.csv (GENIE3, GRNBOOST2, SPEARMAN, PIDC, PPCOR, SCODE, SCSGL), the two directions of a pair
              collapsing to the stronger one. True edges = the undirected pairs of the ground-truth network (self-loops ignored); base rate = true pairs / (n (n - 1) / 2); a pair a method did not rank
              (or scored NaN) gets 0.
  cross_12000 two time points (1 h and 20 h), DIRECTED pairs, on the 12,000-clone split 3,000 | 3,000 | 6,000 (see run_twinfer.py; BEELINE runs on the same cells). Every ordered pair (X -> Y) is ranked,
              true edges = the ground-truth directed edges (self-loops dropped), base rate = true edges / (n (n - 1)). TwINFER's score is |rho_cross| - |rho_s| (absolute values),
              |rho_cross(X at 1 h -> Y at 20 h)| - |C(X, Y)|, with C the twin-shared correlation of the 3,000 twin pairs at 20 h; the score can be negative and is ranked as it is (unscored or NaN pairs rank last).
              "TwINFER |rho_cross|" is the same without the subtraction. BEELINE ranks by |EdgeWeight| (unranked ordered pairs 0); a method that gives both directions the same weight ties them.
  auprc_x  = area under the precision-recall curve divided by the base rate (1.0 = chance).
  top-k    = the k highest-scoring pairs, k = number of true pairs; every pair tied with the k-th score is kept; topk_precision, topk_recall, topk_f1.

Inputs  : <analysis_data>/twinfer_scores/{same_time,cross_12000}/<network>/<network>_rep<k>.csv                       (run_twinfer.py)
          <analysis_data>/beeline_output/{same_time,cross_12000}/<network>/simrep<k>/<METHOD>/rankedEdges.csv        (BEELINE)
          <simulation_folder>/<network>/GroundTruthNetwork.csv                                                      (gene_<i> names; the network BEELINE was scored against)
Outputs : <plot_data>/replicates.csv, summary_by_network.csv, same_time_<metric>.csv                       (same_time; one row per network, replicate and method; wide tables network x method)
          <plot_data>/replicates_directed.csv, summary_directed_by_network.csv, directed_<metric>.csv     (cross_12000)
Usage   : source env.sh; python compute_metrics.py
Requires: numpy, pandas, scikit-learn
Runtime : seconds
"""
import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DESIGNS = {"same_time": "z_rho_Delta"}               # undirected design: TwINFER score column [2026-11-11 changed: the all-clones cross_time design was removed]
# BEELINE = ["GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]      # [2026-11-12: SPEARMAN (compute_spearman_baseline.py) replaces the PEARSON baseline]
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]


def strongest_per_pair(ranked):
    """Self-loops dropped, NaN scores = 0, one row per unordered pair (its larger |score|)."""
    ranked = ranked[ranked.Gene1 != ranked.Gene2].copy()
    ranked["score"] = ranked.EdgeWeight.fillna(0.0).abs()
    ranked["pair"] = [frozenset(p) for p in zip(ranked.Gene1, ranked.Gene2)]
    return ranked.sort_values("score", ascending=False).drop_duplicates("pair").reset_index(drop=True)


def score(ranked, genes, true_pairs):
    pairs = [frozenset(p) for p in combinations(genes, 2)]
    base = len(true_pairs) / len(pairs)
    pred = strongest_per_pair(ranked)
    lookup = dict(zip(pred.pair, pred.score))
    labels = [int(p in true_pairs) for p in pairs]
    precision, recall, _ = precision_recall_curve(labels, [lookup.get(p, 0.0) for p in pairs])
    auprc = float(auc(recall, precision))
    k = len(true_pairs)                                              # top-k with ties: keep everything scoring at least the k-th score
    if pred.empty:
        selected = set()
    else:
        threshold = max(pred.score[pred.score > 0].min() if (pred.score > 0).any() else 0.0, pred.score.iloc[min(len(pred), k) - 1])
        selected = set(pred.pair[pred.score >= threshold])
    tp = len(selected & true_pairs)
    p = tp / len(selected) if selected else 0.0
    r = tp / k
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return dict(auprc=auprc, base_rate=base, auprc_x=auprc / base, topk_precision=p, topk_recall=r, topk_f1=f1, k=k, n_selected=len(selected))


def score_directed(table, genes, true_edges, nonneg):
    """table: Gene1, Gene2, score (one row per ordered pair that was scored). true_edges: set of (gene_a, gene_b). Signed scores are ranked as they are; nonneg=True ranks BEELINE-style (unranked = 0, zeros never selected)."""
    pairs = [(a, b) for a in genes for b in genes if a != b]
    lookup = table[table.Gene1 != table.Gene2].groupby(["Gene1", "Gene2"]).score.max().to_dict()
    floor = 0.0 if nonneg else (np.nanmin(list(lookup.values())) - 1.0 if lookup else -1.0)
    scores = np.array([lookup.get(p, floor) for p in pairs], float)
    scores = np.where(np.isnan(scores), floor, scores)
    labels = np.array([p in true_edges for p in pairs], int)
    k, base = int(labels.sum()), labels.mean()
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(auc(recall, precision))
    kth = np.sort(scores)[::-1][min(k, len(scores)) - 1]
    threshold = max(scores[scores > 0].min() if (scores > 0).any() else np.inf, kth) if nonneg else kth
    selected = scores >= threshold
    tp = int((labels.astype(bool) & selected).sum())
    p, r = (tp / selected.sum() if selected.any() else 0.0), tp / k
    return dict(auprc=auprc, base_rate=base, auprc_x=auprc / base, topk_precision=p, topk_recall=r, topk_f1=(2 * p * r / (p + r) if p + r > 0 else 0.0), k=k, n_selected=int(selected.sum()))


def directed(args):
    rows = []
    for net in NETWORKS:
        n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
        genes = [f"gene_{i + 1}" for i in range(n_genes)]
        truth = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
        true_edges = {p for p in zip(truth.Gene1, truth.Gene2) if p[0] != p[1]}
        for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / "cross_12000" / net).glob("*.csv")):
            rep = int(re.search(r"_rep(\d+)$", score_file.stem).group(1))
            z = pd.read_csv(score_file)
            both = lambda f: pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": f(z.rho_cross_12)}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": f(z.rho_cross_21)})])
            # minus = pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": z.rho_cross_12.abs() - z.C.abs()}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": z.rho_cross_21.abs() - z.C.abs()})])   # [2026-11-18 replaced: direction score = sandwich z_dir when the scores have it (user)]
            # minus = pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": z.rho_cross_12.abs() - z.C.abs()}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": z.rho_cross_21.abs() - z.C.abs()})])   # [2026-11-18 renamed: C -> rho_s]
            minus = pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": z.rho_cross_12.abs() - z.rho_s.abs()}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": z.rho_cross_21.abs() - z.rho_s.abs()})])
            if "z_dir_12" in z:
                minus = pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": z.z_dir_12}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": z.z_dir_21})])
            for method, table, nonneg in (("TwINFER", minus, False), ("TwINFER |rho_cross|", both(np.abs), True)):
                rows.append(dict(design="cross_12000", network=net, rep=rep, method=method, **score_directed(table, genes, true_edges, nonneg)))
            for method in BEELINE:
                f = Path(args.analysis_data) / "beeline_output" / "cross_12000" / net / f"simrep{rep}" / method / "rankedEdges.csv"
                if f.exists():
                    e = pd.read_csv(f, sep="\t")
                    rows.append(dict(design="cross_12000", network=net, rep=rep, method=method,
                                     **score_directed(pd.DataFrame({"Gene1": e.Gene1, "Gene2": e.Gene2, "score": e.EdgeWeight.abs().fillna(0.0)}), genes, true_edges, True)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    reps = pd.DataFrame(rows)
    reps.to_csv(out / "replicates_directed.csv", index=False)
    summary = reps.groupby(["design", "network", "method"], as_index=False)[METRICS].mean()
    summary["n_runs"] = reps.groupby(["design", "network", "method"]).size().values
    summary.to_csv(out / "summary_directed_by_network.csv", index=False)
    for metric in METRICS:
        wide = summary.pivot(index="network", columns="method", values=metric).loc[NETWORKS]
        wide[["TwINFER", "TwINFER |rho_cross|"] + BEELINE].to_csv(out / f"directed_{metric}.csv")
    print("directed:")
    print(summary.groupby("method")[["auprc_x", "topk_f1"]].mean().round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    args = parser.parse_args()
    rows = []
    for design, column in DESIGNS.items():
        for net in NETWORKS:
            n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
            genes = [f"gene_{i + 1}" for i in range(n_genes)]
            truth = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
            true_pairs = {frozenset(p) for p in zip(truth.Gene1, truth.Gene2) if p[0] != p[1]}
            for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / design / net).glob("*.csv")):
                rep = int(re.search(r"_rep(\d+)$", score_file.stem).group(1))
                z = pd.read_csv(score_file)
                ranked = {"TwINFER": pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "EdgeWeight": z[column]})}
                for method in BEELINE:
                    f = Path(args.analysis_data) / "beeline_output" / design / net / f"simrep{rep}" / method / "rankedEdges.csv"
                    if f.exists():
                        ranked[method] = pd.read_csv(f, sep="\t")
                for method, r in ranked.items():
                    rows.append(dict(design=design, network=net, rep=rep, method=method, **score(r, genes, true_pairs)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    replicates = pd.DataFrame(rows)
    replicates.to_csv(out / "replicates.csv", index=False)
    summary = replicates.groupby(["design", "network", "method"], as_index=False)[METRICS].mean()
    summary["n_runs"] = replicates.groupby(["design", "network", "method"]).size().values
    summary.to_csv(out / "summary_by_network.csv", index=False)
    for design in DESIGNS:
        for metric in METRICS:
            wide = summary[summary.design == design].pivot(index="network", columns="method", values=metric).loc[NETWORKS]
            wide[["TwINFER"] + BEELINE].to_csv(out / f"{design}_{metric}.csv")
    print(replicates.groupby(["design", "method"]).size().unstack("method").to_string())
    print(summary.groupby(["design", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())
    if (Path(args.analysis_data) / "twinfer_scores" / "cross_12000").exists():
        directed(args)


if __name__ == "__main__":
    main()
