"""Score the edges inferred by TwINFER and by the BEELINE methods against the true network: AUPRC x base rate and top-k F1.

Edges are scored as UNDIRECTED pairs (TwINFER's twin statistic has no direction here), self-loops are dropped, every method ranks by |score|:
  TwINFER   |z_rho_Delta| (scheme t20_all, one time point) or |cc| (scheme t1_t20, twin cross-correlation of two time points), from run_twinfer.py
  BEELINE   |EdgeWeight| of rankedEdges.csv from beeline/run_beeline.py (GENIE3, GRNBOOST2, SPEARMAN, PIDC, PPCOR, SCODE, SCSGL)
  - the two directions of a pair collapse to the stronger one; a pair a method did not rank (or scored NaN) gets 0
  - true edges = the undirected pairs of the connectivity matrix; base rate = true pairs / (n (n - 1) / 2)
  - auprc_x  = area under the precision-recall curve over all n (n - 1) / 2 pairs, divided by the base rate (1.0 = chance, a random ranking)
  - top-k    = the k highest-scoring pairs with k = number of true pairs; every pair tied with the k-th score is kept (so more than k pairs
               can be selected); topk_precision, topk_recall, topk_f1 of the selected pairs
DIRECTED scoring (scheme "directed", run with --directed_only): every ordered pair (X -> Y) is ranked against the directed edges of the connectivity matrix (rows = regulators, columns = targets; self-loops dropped),
base rate = true edges / (n (n - 1)). TwINFER's directed score is |rho_cross| - |rho_s|, each absolute value taken first: |rho_cross(X at 1 h -> Y at 20 h)| - |C of X and Y in the twin pairs at 20 h|
(run_twinfer.py, scheme directed); it can be negative and is ranked as it is (unscored or NaN pairs rank last). "TwINFER |rho_cross|" is the same without the subtraction. BEELINE ranks ordered pairs by
|EdgeWeight| (unranked 0, both directions of a symmetric method tie). The BEELINE runs are those of the old two-time-point inputs (same clone split as the directed score), in
<analysis_data>/beeline_output/t1_t20 (--directed_beeline; package-split BEELINE runs). Top-k: k = number of true directed edges, every pair tied with the k-th score is kept.
Network type = the topology without its _rep<r> suffix (r = 0, 1, 2: three random networks per type); each simulation replicate (0-9) is one run.

Inputs  : <analysis_data>/twinfer_scores/<scheme>/<set>/<network>_rep<k>.csv      (run_twinfer.py; scheme t20_all = one time point, all 12,000 cells)
          <analysis_data>/beeline_output/<scheme>/<set>/<network>/simrep<k>/<METHOD>/rankedEdges.csv   (beeline/run_beeline.py)
          <input_folder>/<set>/<network>.txt                              (true network)
Outputs : <plot_data>/replicates.csv        one row per scheme, set, network, simulation replicate and method
          <plot_data>/summary_by_type.csv   mean over the runs of a network type (n_runs = number of runs)
          <plot_data>/<scheme>_<set>_<metric>.csv    wide table, network type x method (the data of the radar plots)
Usage   : source env.sh; python compute_metrics.py [--schemes t20_all t1_t20] [--sets ...]     |     python compute_metrics.py --directed_only
          directed outputs: <plot_data>/replicates_directed.csv, summary_directed_by_type.csv, directed_<set>_<metric>.csv
Requires: numpy, pandas, scikit-learn
Runtime : seconds
"""
# %% Imports
import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
SCHEMES = {"t20_all": ("TwINFER |z_U|", "z_rho_Delta"), "t1_t20": ("TwINFER |cc|", "cc")}     # scheme: (method label, score column)
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]  # SPEARMAN (compute_spearman_baseline.py) replaces the PEARSON baseline
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]


# %% Functions
def true_pairs_of(matrix):
    """Undirected true pairs {gene_i, gene_j} of a signed matrix (rows = regulators, columns = targets); self-loops ignored."""
    return {frozenset((f"gene_{i + 1}", f"gene_{j + 1}")) for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}


def strongest_per_pair(ranked):
    """Self-loops dropped, NaN scores = 0, one row per unordered pair (its larger |score|)."""
    ranked = ranked[ranked.Gene1 != ranked.Gene2].copy()
    ranked["score"] = ranked.EdgeWeight.fillna(0.0).abs()
    ranked["pair"] = [frozenset(p) for p in zip(ranked.Gene1, ranked.Gene2)]
    return ranked.sort_values("score", ascending=False).drop_duplicates("pair").reset_index(drop=True)


def score(ranked, genes, true_pairs):
    """genes: the gene names gene_1 ... gene_n; true_pairs: set of frozenset({gene_i, gene_j})."""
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
    """Directed metrics of every synthetic network and replicate from the directed TwINFER scores (|rho_cross| and |rho_cross| - |rho_s|) against the true edge directions."""
    rows = []
    for name in args.sets:
        for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / "directed" / name).glob("*.csv")):
            network, replicate = re.match(r"(.+)_rep(\d+)$", score_file.stem).groups()
            matrix = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
            genes = [f"gene_{i + 1}" for i in range(len(matrix))]
            true_edges = {(genes[i], genes[j]) for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}
            z = pd.read_csv(score_file)
            def both(f12, f21):
                """Edge table in both directions: (gene_1, gene_2) with ``f12`` and (gene_2, gene_1) with ``f21`` as scores."""
                return pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": f12}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": f21})])
            # minus = both(z.rho_cross_12.abs() - z.rho_s.abs(), z.rho_cross_21.abs() - z.rho_s.abs())  # old fallback without z-scores
            missing = [c for c in ("z_rho_dag_minus_rho_s_12", "z_rho_dag_minus_rho_s_21") if c not in z]
            if missing:
                raise ValueError(f"{score_file}: missing {missing}; rerun run_twinfer.py with --variance exact")
            minus = pd.concat([pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "score": z.z_rho_dag_minus_rho_s_12}), pd.DataFrame({"Gene1": z.gene_2, "Gene2": z.gene_1, "score": z.z_rho_dag_minus_rho_s_21})])
            cross = both(z.rho_cross_12.abs(), z.rho_cross_21.abs())
            base = dict(design="directed", set=name, network_type=re.sub(r"_rep\d+$", "", network), network=network, sim_rep=int(replicate))
            rows.append(dict(base, method="TwINFER", **score_directed(minus, genes, true_edges, False)))
            rows.append(dict(base, method="TwINFER |rho_cross|", **score_directed(cross, genes, true_edges, True)))
            for method in BEELINE:
                f = Path(args.directed_beeline) / name / network / f"simrep{replicate}" / method / "rankedEdges.csv"
                if f.exists():
                    e = pd.read_csv(f, sep="\t")
                    rows.append(dict(base, method=method, **score_directed(pd.DataFrame({"Gene1": e.Gene1, "Gene2": e.Gene2, "score": e.EdgeWeight.abs().fillna(0.0)}), genes, true_edges, True)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    reps = pd.DataFrame(rows)
    reps.to_csv(out / "replicates_directed.csv", index=False)
    keys = ["design", "set", "network_type", "method"]
    topology = reps.groupby(keys[:3] + ["network", "method"], as_index=False)[METRICS].mean()
    summary = topology.groupby(keys, as_index=False)[METRICS].mean()
    summary["n_runs"] = reps.groupby(keys).size().values
    summary.to_csv(out / "summary_directed_by_type.csv", index=False)
    for name in args.sets:
        for metric in METRICS:
            wide = summary[summary.set == name].pivot(index="network_type", columns="method", values=metric)
            wide[["TwINFER", "TwINFER |rho_cross|"] + [m for m in BEELINE if m in wide]].to_csv(out / f"directed_{name}_{metric}.csv")
    print("directed:", reps.groupby(["set", "method"]).size().unstack("method").to_string(), sep="\n")
    print(summary.groupby(["set", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


def main():
    """Command line entry point of the script: score the edges inferred by TwINFER and by the BEELINE methods against the true network: AUPRC x base rate and top-k F1."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--directed_only", action="store_true", help="only the directed scoring (scheme directed)")
    parser.add_argument("--directed_beeline", default=str(FIGURE / "analysis_data" / "beeline_output" / "t1_t20"), help="BEELINE runs of the directed comparison")
    args = parser.parse_args()
    if args.directed_only:
        directed(args)
        return
    rows = []
    for scheme in args.schemes:
        label, column = SCHEMES[scheme]
        for name in args.sets:
            if name == "cycle_networks" and not (Path(args.analysis_data) / "beeline_output" / scheme / name).exists():
                continue                                                 # no BEELINE results for the pure cycles in this scheme (yet): not scored
            for score_file in sorted((Path(args.analysis_data) / "twinfer_scores" / scheme / name).glob("*.csv")):
                network, replicate = re.match(r"(.+)_rep(\d+)$", score_file.stem).groups()
                matrix = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
                genes = [f"gene_{i + 1}" for i in range(len(matrix))]
                true_pairs = true_pairs_of(matrix)
                z = pd.read_csv(score_file)
                ranked = {label: pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "EdgeWeight": z[column]})}
                for method in BEELINE:
                    f = Path(args.analysis_data) / "beeline_output" / scheme / name / network / f"simrep{replicate}" / method / "rankedEdges.csv"
                    if f.exists():
                        ranked[method] = pd.read_csv(f, sep="\t")
                for method, r in ranked.items():
                    rows.append(dict(scheme=scheme, set=name, network_type=re.sub(r"_rep\d+$", "", network), network=network, sim_rep=int(replicate),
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
            if part.empty:                                               # e.g. the pure cycles without BEELINE results in this scheme
                continue
            for metric in METRICS:
                wide = part.pivot(index="network_type", columns="method", values=metric)
                wide[["TwINFER"] + [m for m in BEELINE if m in wide]].to_csv(out / f"{scheme}_{name}_{metric}.csv")
    print(replicates.groupby(["scheme", "set", "method"]).size().unstack("method").to_string())
    print(summary.groupby(["scheme", "set", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


# %% Main
if __name__ == "__main__":
    main()
