"""TwINFER scenario and true edge of every gene pair of the benchmark networks, from the same-time scores (20 h after the division).

The scenarios are those of `twinfer.inference.covariance_decomposition_z_scores.classify_inference_scenario`:
    1 no regulation, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity
A pair is a true edge if either gene regulates the other in the network the data were simulated from. Self-regulation is ignored.

Input
    <analysis_data>/twinfer_scores/{t20_all/<set>, same_time/<network>}/<network>_rep<k>.csv    written by run_twinfer.py
    the true networks: input_folder/<set>/<network>.txt (synthetic), GroundTruthNetwork.csv next to the simulations (real)
Output
    <plot_data>/pair_scenarios.csv    one row per network, replicate and gene pair; read by nonedge_correlated_pairs.py
Example
    source env.sh
    python pair_scenarios.py --set synthetic
"""
# %% Imports
import argparse
from pathlib import Path

import pandas as pd

from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario
from twinfer.utils.paths import get_data_root

# %% Settings
BENCHMARKS = get_data_root().parent / "final_figure_data" / "benchmarks"
SYNTHETIC, REAL = BENCHMARKS / "synthetic_network", BENCHMARKS / "real_network"
SIMULATIONS = REAL / "simulation_data" / "real_networks_rule_model_ssa_or_12k"
Z_SCORES = ["z_rho", "z_rho_s", "z_rho_Delta"]


# %% Functions
def synthetic_edges(network_set, network):
    """True gene pairs of a synthetic network, from its signed matrix (rows = regulators, columns = targets)."""
    matrix = pd.read_csv(SYNTHETIC / "input_folder" / network_set / f"{network}.txt", header=None).to_numpy()
    return {frozenset((f"gene_{i + 1}", f"gene_{j + 1}")) for i, j in zip(*matrix.nonzero()) if i != j}


def real_edges(network):
    """True gene pairs of a real network."""
    edges = pd.read_csv(SIMULATIONS / network / "GroundTruthNetwork.csv")
    return {frozenset(pair) for pair in zip(edges.Gene1, edges.Gene2) if pair[0] != pair[1]}


def pair_table(kind):
    """One row per gene pair of every run of the "synthetic" or "real" networks: z-scores, scenario and whether it is a true edge."""
    scores = (
        SYNTHETIC / "analysis_data_12k_clones" / "twinfer_scores" / "t20_all"
        if kind == "synthetic"
        else REAL / "analysis_data" / "twinfer_scores" / "same_time"
    )
    edges, tables = {}, []
    for file in sorted(scores.glob("*/*.csv")):
        network, replicate = file.stem.rsplit("_rep", 1)
        network_set = file.parent.name if kind == "synthetic" else "real"
        if network not in edges:
            edges[network] = synthetic_edges(network_set, network) if kind == "synthetic" else real_edges(network)
        table = pd.read_csv(file)[["gene_1", "gene_2"] + Z_SCORES]
        table.insert(0, "rep", int(replicate))
        table.insert(0, "network", network)
        table.insert(0, "set", network_set)
        table["edge"] = [frozenset(pair) in edges[network] for pair in zip(table.gene_1, table.gene_2)]
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    table["scenario"] = classify_inference_scenario(*(table[z] for z in Z_SCORES))
    return table


# %% Main
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    parser.add_argument("--output", type=Path, help="folder of the table (default: the plot data folder of the set)")
    args = parser.parse_args()
    for kind, plot_data in (("synthetic", SYNTHETIC / "plot_data_12k_clones"), ("real", REAL / "plot_data")):
        if args.set in (kind, "both"):
            result = pair_table(kind)
            result.to_csv((args.output or plot_data) / "pair_scenarios.csv", index=False)
            print(f"{kind}: {len(result)} pairs; scenarios {result.scenario.value_counts().sort_index().to_dict()}")
