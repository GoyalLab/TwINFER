"""Score the edges inferred by TwINFER and the other methods against the true synthetic networks: AUPRC x base rate and top-k F1.

Undirected (default, one time point): every unordered gene pair is ranked by |z_rho_Delta| (TwINFER) or by its |EdgeWeight|
(other methods, the stronger of the two directions).
Directed (--directed_only, 1 h and 20 h): every ordered pair is ranked by the z-score of |rho_dag| - |rho_s| (TwINFER) or by
|EdgeWeight| (other methods).

Self-loops are ignored.
  auprc_x   area under the precision-recall curve divided by the share of true edges among all pairs (1.0 = random ranking)
  topk_*    precision, recall and F1 of the k highest-scoring pairs, k = number of true edges; pairs tied with the k-th are kept
Scores that differ only by floating-point rounding count as tied (tied_scores.py).
Pairs that a method did not score get 0 (TwINFER, directed: they rank last).

Input     <analysis_data>/twinfer_scores/{t20_all,directed}/<set>/<network>_replicate<k>.csv
          <analysis_data>/beeline_output/{t20_all,t1_t20}/<set>/<network>/replicate<k>/<METHOD>/rankedEdges.csv
          <input_folder>/<set>/<network>.txt    signed matrix, rows = regulators, columns = targets
Output    <plot_data>/replicates.csv, summary_by_type.csv, t20_all_<set>_<metric>.csv
          <plot_data>/replicates_directed.csv, summary_directed_by_type.csv, directed_<set>_<metric>.csv
Example   python3 run_analysis.py metrics    (calls this script with the folders of the settings file)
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
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
SCHEMES = {"t20_all": ("TwINFER |z_rho_Delta|", "z_rho_Delta")}     # scheme: (method label, score column)
BEELINE = ["GENIE3", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]


# %% Functions
def true_pairs_of(matrix):
    """Undirected true pairs {gene_i, gene_j} of a signed matrix (rows = regulators, columns = targets); self-loops ignored."""
    return {frozenset((f"gene_{i + 1}", f"gene_{j + 1}")) for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}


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
    for name in args.sets:
        for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / "directed" / name).glob("*.csv")):
            network, replicate = re.match(r"(.+)_replicate(\d+)$", score_file.stem).groups()
            matrix = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
            genes = [f"gene_{i + 1}" for i in range(len(matrix))]
            true_edges = {(genes[i], genes[j]) for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}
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
            base = dict(design="directed", set=name, network_type=re.sub(r"_network\d+$", "", network), network=network, replicate=int(replicate))
            rows.append(dict(base, method="TwINFER", **score_directed(minus, genes, true_edges, False)))
            for method in BEELINE:
                f = Path(args.directed_beeline) / name / network / f"replicate{replicate}" / method / "rankedEdges.csv"
                if f.exists():
                    e = pd.read_csv(f, sep="\t")
                    rows.append(
                        dict(
                            base,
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
    keys = ["design", "set", "network_type", "method"]
    topology = replicates.groupby(keys[:3] + ["network", "method"], as_index=False)[METRICS].mean()
    summary = topology.groupby(keys, as_index=False)[METRICS].mean()
    summary["n_runs"] = replicates.groupby(keys).size().values
    summary.to_csv(out / "summary_directed_by_type.csv", index=False)
    for name in args.sets:
        for metric in METRICS:
            wide = summary[summary.set == name].pivot(index="network_type", columns="method", values=metric)
            wide[["TwINFER"] + [m for m in BEELINE if m in wide]].to_csv(out / f"directed_{name}_{metric}.csv")
    print("directed:", replicates.groupby(["set", "method"]).size().unstack("method").to_string(), sep="\n")
    print(summary.groupby(["set", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--directed_only", action="store_true", help="only the directed scoring (scheme directed)")
    parser.add_argument(
        "--directed_beeline", default=str(FIGURE / "analysis_data" / "beeline_output" / "t1_t20"), help="results of the other methods on 1 h and 20 h"
    )
    args = parser.parse_args()
    if args.directed_only:
        directed(args)
        return
    rows = []
    for scheme in args.schemes:
        label, column = SCHEMES[scheme]
        for name in args.sets:
            if name == "cycle_networks" and not (Path(args.analysis_data) / "beeline_output" / scheme / name).exists():
                continue                                                 # other methods not run on these networks in this scheme
            for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / scheme / name).glob("*.csv")):
                network, replicate = re.match(r"(.+)_replicate(\d+)$", score_file.stem).groups()
                matrix = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
                genes = [f"gene_{i + 1}" for i in range(len(matrix))]
                true_pairs = true_pairs_of(matrix)
                z = pd.read_csv(score_file)
                ranked = {label: pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "EdgeWeight": z[column]})}
                for method in BEELINE:
                    f = Path(args.analysis_data) / "beeline_output" / scheme / name / network / f"replicate{replicate}" / method / "rankedEdges.csv"
                    if f.exists():
                        ranked[method] = pd.read_csv(f, sep="\t")
                for method, r in ranked.items():
                    rows.append(dict(scheme=scheme, set=name, network_type=re.sub(r"_network\d+$", "", network), network=network, replicate=int(replicate),
                                     method="TwINFER" if method == label else method, **score(r, genes, true_pairs)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    replicates = pd.DataFrame(rows)
    replicates.to_csv(out / "replicates.csv", index=False)
    # mean over the 10 simulation replicates of a topology first, then over the 3 topologies of a type
    keys = ["scheme", "set", "network_type", "method"]
    topology = replicates.groupby(keys[:3] + ["network", "method"], as_index=False)[METRICS].mean()
    summary = topology.groupby(keys, as_index=False)[METRICS].mean()
    summary["n_runs"] = replicates.groupby(keys).size().values
    summary.to_csv(out / "summary_by_type.csv", index=False)
    for scheme in args.schemes:
        for name in args.sets:
            part = summary[(summary.scheme == scheme) & (summary.set == name)]
            if part.empty:                                               # set not scored in this scheme
                continue
            for metric in METRICS:
                wide = part.pivot(index="network_type", columns="method", values=metric)
                wide[["TwINFER"] + [m for m in BEELINE if m in wide]].to_csv(out / f"{scheme}_{name}_{metric}.csv")
    print(replicates.groupby(["scheme", "set", "method"]).size().unstack("method").to_string())
    print(summary.groupby(["scheme", "set", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


# %% Main
if __name__ == "__main__":
    main()
