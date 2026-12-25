"""Signed scores of TwINFER and the BEELINE methods on the synthetic networks: signed AUPRC x base rate and signed top-k F1 (see paper_analysis/benchmarks/analysis_code/signed_scoring.py).

Three designs (cross_time = plain |rho_cross| with its sign, kept apart from the new metric), both sets (six_gene_random_networks, cycle_chain_autoreg_networks), 10 replicates per topology:
  t20_all   undirected pairs: TwINFER ranks by |z_rho_Delta| and its sign is the sign of z_rho_Delta;  BEELINE on the same 12,000 cells at 20 h (sign of the weight)
  directed  ordered pairs X -> Y: TwINFER ranks by |rho_cross| - |rho_s| (absolute values subtracted) and its sign is the sign of rho_cross in that direction;
            BEELINE on the same clone split (the package-split two-time-point runs, <analysis_data>/beeline_output/t1_t20)
True positions: the (pair, sign) of the signed connectivity matrix (rows = regulators, columns = targets; self-loops ignored). Network type = topology without its _rep<r> suffix; each value is the mean
over the 10 replicates of a topology and then over the 3 topologies of the type.

Inputs  : <analysis_data>/twinfer_scores/{t20_all,directed}/<set>/<network>_rep<k>.csv   <analysis_data>/beeline_output/t20_all/<set>/<network>/simrep<k>/<METHOD>/rankedEdges.csv
          <input_folder>/<set>/<network>.txt
Outputs : <plot_data>/replicates_signed.csv, summary_signed_by_type.csv
Usage   : source env.sh; python compute_metrics_signed.py
Requires: numpy, pandas, scikit-learn
"""
# %% Imports
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from paper_analysis.benchmarks.analysis_code.signed_scoring import SIGNLESS, beeline_items, score_signed, spearman_signs
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]  # SPEARMAN (compute_spearman_baseline.py) replaces the PEARSON baseline
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]
DESIGNS = {"t20_all": dict(scores="t20_all", directed=False), "directed": dict(scores="directed", directed=True),
           "cross_time": dict(scores="directed", directed=True)}      # cross_time: plain |rho_cross| (no |rho_s| subtracted), sign of rho_cross


# %% Functions
def twinfer_items(z, design, score_file="score table"):
    """Scores of TwINFER for the signed metrics: {pair or directed pair: (|score|, sign)} for the design (t20_all, cross time, directed)."""
    if design == "t20_all":
        return {frozenset((a, b)): (abs(v), 1 if v >= 0 else -1) for a, b, v in zip(z.gene_1, z.gene_2, z.z_rho_Delta) if np.isfinite(v)}
    out = {}
    if design == "cross_time":                                             # plain |rho_cross| ranks, sign of rho_cross
        for a, b, r12, r21 in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21):
            if np.isfinite(r12) and np.isfinite(r21):
                out[(a, b)] = (abs(r12), 1 if r12 >= 0 else -1)
                out[(b, a)] = (abs(r21), 1 if r21 >= 0 else -1)
        return out
    missing = [c for c in ("z_rho_dag_minus_rho_s_12", "z_rho_dag_minus_rho_s_21") if c not in z]
    if missing:
        raise ValueError(f"{score_file}: missing {missing}; rerun run_twinfer.py with --variance exact")
    # Direction test, z = (|rho_cross| - |rho_s|) / jackknife standard error, ranked using the sign of rho_cross
    for a, b, r12, r21, d12, d21 in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.z_rho_dag_minus_rho_s_12, z.z_rho_dag_minus_rho_s_21):
        if np.isfinite(d12) and np.isfinite(d21):
            out[(a, b)] = (d12, 1 if r12 >= 0 else -1)
            out[(b, a)] = (d21, 1 if r21 >= 0 else -1)
    # old fallback without z-scores:
    # for a, b, r12, r21, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.rho_s):
    #     if np.isfinite(r12) and np.isfinite(c):
    #         out[(a, b)] = (abs(r12) - abs(c), 1 if r12 >= 0 else -1)
    #         out[(b, a)] = (abs(r21) - abs(c), 1 if r21 >= 0 else -1)
    return out


def main():
    """Command line entry point of the script: signed scores of TwINFER and the BEELINE methods on the synthetic networks: signed AUPRC x base rate and signed top-k F1 (see paper_analysis/benchmarks/analysis_code/signed_scoring.py)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--directed_beeline", default=str(FIGURE / "analysis_data" / "beeline_output" / "t1_t20"))
    args = parser.parse_args()
    rows = []
    for design, cfg in DESIGNS.items():
        directed = cfg["directed"]
        for name in SETS:
            if name == "cycle_networks" and not directed and not (Path(args.analysis_data) / "beeline_output" / "t20_all" / name).exists():
                continue                                                 # no one-time-point BEELINE results for the pure cycles (yet): not scored
            for f in sorted((Path(args.analysis_data) / "twinfer_scores" / cfg["scores"] / name).glob("*.csv")):
                network, rep = re.match(r"(.+)_rep(\d+)$", f.stem).groups()
                matrix = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
                genes = [f"gene_{i + 1}" for i in range(len(matrix))]
                true_positions = {((genes[i], genes[j]) if directed else frozenset((genes[i], genes[j])), 1 if matrix[i, j] > 0 else -1)
                                  for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}
                runs = {"TwINFER": (twinfer_items(pd.read_csv(f), design, f), False)}
                root = Path(args.directed_beeline) if directed else Path(args.analysis_data) / "beeline_output" / "t20_all"
                sp = root / name / network / f"simrep{rep}" / "SPEARMAN" / "rankedEdges.csv"
                signs = spearman_signs(pd.read_csv(sp, sep="\t"), directed) if sp.exists() else None       # sign of the Spearman correlation: the sign of the methods without a sign
                for m in BEELINE:
                    g = root / name / network / f"simrep{rep}" / m / "rankedEdges.csv"
                    if g.exists():
                        runs[m] = (beeline_items(pd.read_csv(g, sep="\t"), directed, signs=(signs if m in SIGNLESS else None)), True)
                for method, (items, nonneg) in runs.items():
                    rows.append(dict(design=design, set=name, network_type=re.sub(r"_rep\d+$", "", network), network=network, sim_rep=int(rep), method=method,
                                     **score_signed(items, genes, true_positions, directed, nonneg)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    reps = pd.DataFrame(rows)
    reps.to_csv(out / "replicates_signed.csv", index=False)
    keys = ["design", "set", "network_type", "method"]
    topology = reps.groupby(keys[:3] + ["network", "method"], as_index=False)[METRICS].mean()
    summary = topology.groupby(keys, as_index=False)[METRICS].mean()
    summary["n_runs"] = reps.groupby(keys).size().values
    summary.to_csv(out / "summary_signed_by_type.csv", index=False)
    print(summary.groupby(["design", "set", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


# %% Main
if __name__ == "__main__":
    main()
