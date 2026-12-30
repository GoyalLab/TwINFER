"""Signed AUPRC x base rate and signed top-k F1 of TwINFER and the other methods on the real networks.

An edge counts as recovered only if its sign (activation or repression) is right as well; see ../../analysis_code/signed_scoring.py.
  same_time   unordered pairs, one time point: TwINFER ranks by |z_rho_Delta|, sign of z_rho_Delta
  directed    ordered pairs, 1 h and 20 h: TwINFER ranks by the z-score of |rho_dag| - |rho_s|, sign of rho_dag in that direction

Input     <analysis_data>/twinfer_scores/{same_time,two_time_points}/<network>/<network>_replicate<k>.csv
          <analysis_data>/beeline_output/{same_time,two_time_points}/<network>/replicate<k>/<METHOD>/rankedEdges.csv
          <simulation_folder>/<network>/{GroundTruthNetwork.csv,gene_order.txt}
Output    <plot_data>/replicates_signed.csv, summary_signed_by_network.csv
Example   source env.sh; python3 compute_metrics_signed.py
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
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
BEELINE = ["GENIE3", "GENIE3_JITTER", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
METRICS = ["auprc_x", "topk_f1", "topk_precision", "topk_recall"]
DESIGNS = {
    "same_time": dict(scores="same_time", beeline="same_time", directed=False),
    "directed": dict(scores="two_time_points", beeline="two_time_points", directed=True),
}


# %% Functions
def twinfer_items(z, design, score_file="score table"):
    """TwINFER scores as {pair: (score, sign)}; pairs are unordered for same_time and ordered for directed."""
    if design == "same_time":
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
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument(
        "--simulation_folder",
        default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks"),
    )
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
                replicate = int(re.search(r"_replicate(\d+)$", f.stem).group(1))
                runs = {"TwINFER": (twinfer_items(pd.read_csv(f), design, f), False)}
                sp = Path(args.analysis_data) / "beeline_output" / cfg["beeline"] / net / f"replicate{replicate}" / "SPEARMAN" / "rankedEdges.csv"
                signs = spearman_signs(pd.read_csv(sp, sep="\t"), directed) if sp.exists() else None       # sign for the methods without signed weights
                for m in BEELINE:
                    g = Path(args.analysis_data) / "beeline_output" / cfg["beeline"] / net / f"replicate{replicate}" / m / "rankedEdges.csv"
                    if g.exists():
                        runs[m] = (beeline_items(pd.read_csv(g, sep="\t"), directed, signs=(signs if m in SIGNLESS else None)), True)
                for method, (items, nonneg) in runs.items():
                    rows.append(dict(design=design, network=net, replicate=replicate, method=method, **score_signed(items, genes, true_positions, directed, nonneg)))
    out = Path(args.plot_data)
    out.mkdir(parents=True, exist_ok=True)
    replicates = pd.DataFrame(rows)
    replicates.to_csv(out / "replicates_signed.csv", index=False)
    summary = replicates.groupby(["design", "network", "method"], as_index=False)[METRICS].mean()
    summary["n_runs"] = replicates.groupby(["design", "network", "method"]).size().values
    summary.to_csv(out / "summary_signed_by_network.csv", index=False)
    print(summary.groupby(["design", "method"])[["auprc_x", "topk_f1"]].mean().round(3).to_string())


# %% Main
if __name__ == "__main__":
    main()
