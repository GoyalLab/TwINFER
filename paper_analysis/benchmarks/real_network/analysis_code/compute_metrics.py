"""Score the edges inferred by TwINFER and the other methods against the true real networks: AUPRC x base rate and top-k F1.

  same_time         one time point, unordered pairs: ranked by |z_rho_Delta| (TwINFER) or |EdgeWeight| (other methods, the
                    stronger of the two directions)
  two_time_points   1 h and 20 h, ordered pairs: ranked by the z-score of |rho_dag| - |rho_s| (TwINFER) or |EdgeWeight|

Self-loops are ignored.
  auprc_x   area under the precision-recall curve divided by the share of true edges among all pairs (1.0 = random ranking)
  topk_*    precision, recall and F1 of the k highest-scoring pairs, k = number of true edges; pairs tied with the k-th are kept
Scores that differ only by floating-point rounding count as tied (tied_scores.py).
Pairs that a method did not score get 0 (TwINFER, two_time_points: they rank last). Summaries are means over the replicates.

Input     <analysis_data>/twinfer_scores/{same_time,two_time_points}/<network>/<network>_replicate<k>.csv
          <analysis_data>/beeline_output/{same_time,two_time_points}/<network>/replicate<k>/<METHOD>/rankedEdges.csv
          <simulation_folder>/<network>/{GroundTruthNetwork.csv,gene_order.txt}
Output    <plot_data>/replicates.csv, summary_by_network.csv, same_time_<metric>.csv
          <plot_data>/replicates_directed.csv, summary_directed_by_network.csv, directed_<metric>.csv
Example   source env.sh; python3 compute_metrics.py
"""
# %% Imports
import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from paper_analysis.benchmarks.analysis_code.tied_scores import tie_equal_scores
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DESIGNS = {"same_time": "z_rho_Delta"}
BEELINE = ["GENIE3", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]


# %% Functions
def strongest_per_pair(ranked):
    """Self-loops dropped, NaN scores = 0, one row per unordered pair (its larger |score|)."""
    ranked = ranked[ranked.Gene1 != ranked.Gene2].copy()
    ranked["score"] = tie_equal_scores(ranked.EdgeWeight.fillna(0.0).abs())
    ranked["pair"] = [frozenset(p) for p in zip(ranked.Gene1, ranked.Gene2)]
    return ranked.sort_values("score", ascending=False).drop_duplicates("pair").reset_index(drop=True)


def score(ranked, genes, true_pairs):
    """Undirected AUPRC and top-k metrics of one method on one simulation.

    ranked: Gene1, Gene2, EdgeWeight; genes: all gene names; true_pairs: set of frozenset({gene_a, gene_b})."""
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
    """Directed AUPRC and top-k metrics of one method on one simulation.

    table: Gene1, Gene2, score, one row per ordered pair; true_edges: set of (regulator, target).
    nonneg=True: scores are >= 0, unscored pairs get 0 and zeros are never selected.
    nonneg=False: scores can be negative and unscored pairs rank last."""
    pairs = [(a, b) for a in genes for b in genes if a != b]
    lookup = table[table.Gene1 != table.Gene2].groupby(["Gene1", "Gene2"]).score.max().to_dict()
    floor = 0.0 if nonneg else (np.nanmin(list(lookup.values())) - 1.0 if lookup else -1.0)
    scores = np.array([lookup.get(p, floor) for p in pairs], float)
    scores = tie_equal_scores(np.where(np.isnan(scores), floor, scores))
    labels = np.array([p in true_edges for p in pairs], int)
    k, base = int(labels.sum()), labels.mean()
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(auc(recall, precision))
    kth = np.sort(scores)[::-1][min(k, len(scores)) - 1]
    threshold = max(scores[scores > 0].min() if (scores > 0).any() else np.inf, kth) if nonneg else kth
    selected = scores >= threshold
    tp = int((labels.astype(bool) & selected).sum())
    p, r = (tp / selected.sum() if selected.any() else 0.0), tp / k
    return dict(
        auprc=auprc,
        base_rate=base,
        auprc_x=auprc / base,
        topk_precision=p,
        topk_recall=r,
        topk_f1=(2 * p * r / (p + r) if p + r > 0 else 0.0),
        k=k,
        n_selected=int(selected.sum()),
    )


def directed(args):
    """Directed metrics of every network and replicate; writes the directed tables."""
    rows = []
    for net in NETWORKS:
        n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
        genes = [f"gene_{i + 1}" for i in range(n_genes)]
        truth = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
        true_edges = {p for p in zip(truth.Gene1, truth.Gene2) if p[0] != p[1]}
        for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / "two_time_points" / net).glob("*.csv")):
            replicate = int(re.search(r"_replicate(\d+)$", score_file.stem).group(1))
            z = pd.read_csv(score_file)
            missing = [c for c in ("z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx") if c not in z]
            if missing:
                raise ValueError(f"{score_file}: missing {missing}; rerun run_twinfer.py with --variance exact")
            minus = pd.concat(
                [
                    pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": z.z_rho_dag_minus_rho_s_xy}),
                    pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": z.z_rho_dag_minus_rho_s_yx}),
                ]
            )
            rows.append(dict(design="two_time_points", network=net, replicate=replicate, method="TwINFER", **score_directed(minus, genes, true_edges, False)))
            for method in BEELINE:
                f = Path(args.analysis_data) / "beeline_output" / "two_time_points" / net / f"replicate{replicate}" / method / "rankedEdges.csv"
                if f.exists():
                    e = pd.read_csv(f, sep="\t")
                    rows.append(
                        dict(
                            design="two_time_points",
                            network=net,
                            replicate=replicate,
                            method=method,
                            **score_directed(
                                pd.DataFrame({"Gene1": e.Gene1, "Gene2": e.Gene2, "score": e.EdgeWeight.abs().fillna(0.0)}), genes, true_edges, True
                            ),
                        )
                    )
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    replicates = pd.DataFrame(rows)
    replicates.to_csv(out / "replicates_directed.csv", index=False)
    summary = replicates.groupby(["design", "network", "method"], as_index=False)[METRICS].mean()
    summary["n_runs"] = replicates.groupby(["design", "network", "method"]).size().values
    summary.to_csv(out / "summary_directed_by_network.csv", index=False)
    for metric in METRICS:
        wide = summary.pivot(index="network", columns="method", values=metric).loc[NETWORKS]
        wide[["TwINFER"] + BEELINE].to_csv(out / f"directed_{metric}.csv")
    print("directed:")
    print(summary.groupby("method")[["auprc_x", "topk_f1"]].mean().round(3).to_string())


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument(
        "--simulation_folder",
        default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks"),
    )
    args = parser.parse_args()
    rows = []
    for design, column in DESIGNS.items():
        for net in NETWORKS:
            n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
            genes = [f"gene_{i + 1}" for i in range(n_genes)]
            truth = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
            true_pairs = {frozenset(p) for p in zip(truth.Gene1, truth.Gene2) if p[0] != p[1]}
            for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / design / net).glob("*.csv")):
                replicate = int(re.search(r"_replicate(\d+)$", score_file.stem).group(1))
                z = pd.read_csv(score_file)
                ranked = {"TwINFER": pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "EdgeWeight": z[column]})}
                for method in BEELINE:
                    f = Path(args.analysis_data) / "beeline_output" / design / net / f"replicate{replicate}" / method / "rankedEdges.csv"
                    if f.exists():
                        ranked[method] = pd.read_csv(f, sep="\t")
                for method, r in ranked.items():
                    rows.append(dict(design=design, network=net, replicate=replicate, method=method, **score(r, genes, true_pairs)))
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
    if (Path(args.analysis_data) / "twinfer_scores" / "two_time_points").exists():
        directed(args)


# %% Main
if __name__ == "__main__":
    main()
