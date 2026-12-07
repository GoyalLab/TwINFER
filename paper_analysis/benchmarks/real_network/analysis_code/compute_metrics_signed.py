"""Signed scores of TwINFER and the BEELINE methods on the real-network rule-model simulations: signed AUPRC x base rate and signed top-k F1 (see paper_analysis/benchmarks/analysis_code/signed_scoring.py).
10 replicates per network, 12,000 clones. Three designs:
  same_time   undirected pairs, one time point (20 h): TwINFER ranks by |z_rho_Delta| and its sign is the sign of z_rho_Delta; BEELINE on the same cells (sign of the weight)
  directed    ordered pairs X -> Y, two time points, on the 12,000-clone split 3,000 | 3,000 | 6,000 (see run_twinfer.py): TwINFER ranks by |rho_cross| - |rho_s| (absolute values subtracted) and its sign is the
              sign of rho_cross in that direction; BEELINE on the same cells
  cross_time  the same ordered pairs ranked by plain |rho_cross| (no |rho_s| subtracted), with the sign of rho_cross; kept apart from the new metric
True positions: the (pair, sign) of the signed ground truth (self-loops ignored). Only the methods that give a sign are drawn in the signed radars (PEARSON, PPCOR, SCSGL).

Inputs  : <analysis_data>/twinfer_scores/{same_time,cross_12000}/<network>/<network>_rep<k>.csv      <analysis_data>/beeline_output/{same_time,cross_12000}/<network>/simrep<k>/<METHOD>/rankedEdges.csv
          <simulation_folder>/<network>/GroundTruthNetwork.csv  (Gene1, Gene2, Type +/-)
Outputs : <plot_data>/replicates_signed.csv, summary_signed_by_network.csv   (design, network, method; mean over the replicates)
Usage   : source env.sh; python compute_metrics_signed.py
Requires: numpy, pandas, scikit-learn
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# from paper_analysis.benchmarks.signed_scoring import SIGNLESS, beeline_items, score_signed, spearman_signs      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.signed_scoring import SIGNLESS, beeline_items, score_signed, spearman_signs
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
# BEELINE = ["GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]      # [2026-11-12: SPEARMAN (compute_spearman_baseline.py) replaces the PEARSON baseline]
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]
DESIGNS = {"same_time": dict(scores="same_time", beeline="same_time", directed=False), "directed": dict(scores="cross_12000", beeline="cross_12000", directed=True),
           "cross_time": dict(scores="cross_12000", beeline="cross_12000", directed=True)}      # cross_time: plain |rho_cross| (no |rho_s| subtracted), sign of rho_cross


def twinfer_items(z, design):
    if design == "same_time":                                              # undirected: |z_rho_Delta| ranks, its sign is the sign
        return {frozenset((a, b)): (abs(v), 1 if v >= 0 else -1) for a, b, v in zip(z.gene_1, z.gene_2, z.z_rho_Delta) if np.isfinite(v)}
    out = {}
    if design == "cross_time":                                             # plain |rho_cross| ranks, sign of rho_cross
        for a, b, r12, r21 in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21):
            if np.isfinite(r12) and np.isfinite(r21):
                out[(a, b)] = (abs(r12), 1 if r12 >= 0 else -1)
                out[(b, a)] = (abs(r21), 1 if r21 >= 0 else -1)
        return out
    if "z_dir_12" in z:                                                    # [2026-11-18] direction test z_dir ranks ([2026-11-22] exact variance; 'sandwich' until then), sign of rho_cross (user)
        for a, b, r12, r21, d12, d21 in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.z_dir_12, z.z_dir_21):
            if np.isfinite(d12) and np.isfinite(d21):
                out[(a, b)] = (d12, 1 if r12 >= 0 else -1)
                out[(b, a)] = (d21, 1 if r21 >= 0 else -1)
        return out
    # for a, b, r12, r21, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.C):   # [2026-11-18 renamed: C -> rho_s]
    for a, b, r12, r21, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.rho_s):
        if np.isfinite(r12) and np.isfinite(c):
            out[(a, b)] = (abs(r12) - abs(c), 1 if r12 >= 0 else -1)
            out[(b, a)] = (abs(r21) - abs(c), 1 if r21 >= 0 else -1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    args = parser.parse_args()
    rows = []
    for design, cfg in DESIGNS.items():
        directed = cfg["directed"]
        for net in NETWORKS:
            n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
            genes = [f"gene_{i + 1}" for i in range(n_genes)]
            gt = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
            gt = gt[gt.Gene1 != gt.Gene2]
            true_positions = {((a, b) if directed else frozenset((a, b)), 1 if t == "+" else -1) for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type)}
            for f in sorted((Path(args.analysis_data) / "twinfer_scores" / cfg["scores"] / net).glob("*.csv")):
                rep = int(re.search(r"_rep(\d+)$", f.stem).group(1))
                runs = {"TwINFER": (twinfer_items(pd.read_csv(f), design), False)}
                sp = Path(args.analysis_data) / "beeline_output" / cfg["beeline"] / net / f"simrep{rep}" / "SPEARMAN" / "rankedEdges.csv"
                signs = spearman_signs(pd.read_csv(sp, sep="\t"), directed) if sp.exists() else None       # sign of the Spearman correlation: the sign of the methods without a sign
                for m in BEELINE:
                    g = Path(args.analysis_data) / "beeline_output" / cfg["beeline"] / net / f"simrep{rep}" / m / "rankedEdges.csv"
                    if g.exists():
# runs[m] = (beeline_items(pd.read_csv(g, sep="\t"), directed), True)
                        runs[m] = (beeline_items(pd.read_csv(g, sep="\t"), directed, signs=(signs if m in SIGNLESS else None)), True)
                for method, (items, nonneg) in runs.items():
                    rows.append(dict(design=design, network=net, rep=rep, method=method, **score_signed(items, genes, true_positions, directed, nonneg)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    reps = pd.DataFrame(rows)
    reps.to_csv(out / "replicates_signed.csv", index=False)
    summary = reps.groupby(["design", "network", "method"], as_index=False)[METRICS].mean()
    summary["n_runs"] = reps.groupby(["design", "network", "method"]).size().values
    summary.to_csv(out / "summary_signed_by_network.csv", index=False)
    print(summary.groupby(["design", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
