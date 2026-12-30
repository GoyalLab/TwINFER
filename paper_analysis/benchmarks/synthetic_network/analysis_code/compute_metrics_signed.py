"""Signed AUPRC x base rate and signed top-k F1 of TwINFER and the other methods on the synthetic networks.

An edge counts as recovered only if its sign (activation or repression) is right as well; see ../../analysis_code/signed_scoring.py.
  t20_all    unordered pairs, one time point: TwINFER ranks by |z_rho_Delta|, sign of z_rho_Delta
  directed   ordered pairs, 1 h and 20 h: TwINFER ranks by the z-score of |rho_dag| - |rho_s|, sign of rho_dag in that direction
Values are averaged over the simulation replicates of a network, then over the networks of a type.

Input     <analysis_data>/twinfer_scores/{t20_all,directed}/<set>/<network>_replicate<k>.csv
          <analysis_data>/beeline_output/{t20_all,t1_t20}/<set>/<network>/replicate<k>/<METHOD>/rankedEdges.csv
          <input_folder>/<set>/<network>.txt    signed matrix, rows = regulators, columns = targets
Output    <plot_data>/replicates_signed.csv, summary_signed_by_type.csv
Example   python3 run_analysis.py metrics_extra    (calls this script with the folders of the settings file)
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
BEELINE = ["GENIE3", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]
DESIGNS = {"t20_all": dict(scores="t20_all", directed=False), "directed": dict(scores="directed", directed=True)}


# %% Functions
def twinfer_items(z, design, score_file="score table"):
    """TwINFER scores as {pair: (score, sign)}; pairs are unordered for t20_all and ordered for directed."""
    if design == "t20_all":
        return {frozenset((a, b)): (abs(v), 1 if v >= 0 else -1) for a, b, v in zip(z.gene_1, z.gene_2, z.z_rho_Delta) if np.isfinite(v)}
    out = {}
    missing = [c for c in ("z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx") if c not in z]
    if missing:
        raise ValueError(f"{score_file}: missing {missing}; rerun run_twinfer.py with --variance exact")
    # score = z-score of |rho_dag| - |rho_s| (jackknife standard error), sign = sign of rho_dag
    for a, b, r12, r21, d12, d21 in zip(z.gene_1, z.gene_2, z.rho_dag_xy, z.rho_dag_yx, z.z_rho_dag_minus_rho_s_xy, z.z_rho_dag_minus_rho_s_yx):
        if np.isfinite(d12) and np.isfinite(d21):
            out[(a, b)] = (d12, 1 if r12 >= 0 else -1)
            out[(b, a)] = (d21, 1 if r21 >= 0 else -1)
    return out


def main():
    """Command line entry point."""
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
                continue                                                 # other methods not run on these networks at one time point
            for f in sorted((Path(args.analysis_data) / "twinfer_scores" / cfg["scores"] / name).glob("*.csv")):
                network, replicate = re.match(r"(.+)_replicate(\d+)$", f.stem).groups()
                matrix = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
                genes = [f"gene_{i + 1}" for i in range(len(matrix))]
                true_positions = {((genes[i], genes[j]) if directed else frozenset((genes[i], genes[j])), 1 if matrix[i, j] > 0 else -1)
                                  for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}
                runs = {"TwINFER": (twinfer_items(pd.read_csv(f), design, f), False)}
                root = Path(args.directed_beeline) if directed else Path(args.analysis_data) / "beeline_output" / "t20_all"
                sp = root / name / network / f"replicate{replicate}" / "SPEARMAN" / "rankedEdges.csv"
                signs = spearman_signs(pd.read_csv(sp, sep="\t"), directed) if sp.exists() else None       # sign for the methods without signed weights
                for m in BEELINE:
                    g = root / name / network / f"replicate{replicate}" / m / "rankedEdges.csv"
                    if g.exists():
                        runs[m] = (beeline_items(pd.read_csv(g, sep="\t"), directed, signs=(signs if m in SIGNLESS else None)), True)
                for method, (items, nonneg) in runs.items():
                    rows.append(dict(design=design, set=name, network_type=re.sub(r"_network\d+$", "", network), network=network, replicate=int(replicate), method=method,
                                     **score_signed(items, genes, true_positions, directed, nonneg)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    replicates = pd.DataFrame(rows)
    replicates.to_csv(out / "replicates_signed.csv", index=False)
    keys = ["design", "set", "network_type", "method"]
    topology = replicates.groupby(keys[:3] + ["network", "method"], as_index=False)[METRICS].mean()
    summary = topology.groupby(keys, as_index=False)[METRICS].mean()
    summary["n_runs"] = replicates.groupby(keys).size().values
    summary.to_csv(out / "summary_signed_by_type.csv", index=False)
    print(summary.groupby(["design", "set", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


# %% Main
if __name__ == "__main__":
    main()
