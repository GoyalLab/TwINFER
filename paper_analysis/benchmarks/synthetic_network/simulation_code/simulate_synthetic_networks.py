"""Simulate the synthetic benchmark networks: 12,000 clones (twin pairs) per simulation, 10 simulations per network.

Networks (signed matrices in input_folder/, rows = regulators, columns = targets; made by generating_networks.ipynb)
    six_gene_random_networks       15 networks: 5, 9 or 13 activating edges; 9 repressing edges; 9 edges of both signs
    cycle_chain_autoreg_networks   48 networks of 6 or 10 genes with one cycle, half of them with self-regulation
    cycle_networks                 single cycles of 3, 4, 5 and 6 genes
All genes have the same parameters (first row of input_folder/parameters.csv) and regulators add up. The cells are simulated until they are at
steady state, then divide, and both sisters are followed for 48 h.

Output
    <output_root>/<set>/df_<network>_replicate<k>_*.csv and <output_root>/cyclic_g<n>/df_cyclic_g<n>_replicate_<k>_*.csv
    One row per cell and hour: clone_id, replicate (which sister), time_step and the mRNA and protein of every gene.
Example
    source env.sh
    python3 simulate_synthetic_networks.py list    show the simulations and which are done
    python3 simulate_synthetic_networks.py 0       run the first one
    sbatch run_simulate_synthetic_networks.sbatch
Everything that can be changed is in simulation_settings.json. A finished simulation is skipped, so a stopped job can be submitted again.
One simulation takes about 2 h on 52 cores and up to 28 GB.
"""
# %% Imports
import sys
from pathlib import Path

from numba import set_num_threads

from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings
from twinfer.simulation.gillespie_simulations import process_param_set, read_input_matrix
from twinfer.utils.paths import get_data_root

# %% Settings
INPUT_FOLDER = get_data_root().parent / "final_figure_data" / "benchmarks" / "synthetic_network" / "input_folder"
# input_folder/six_gene_random_networks holds more networks than the benchmark uses.
SIX_GENE_TYPES = ("grn_n6_e5_pos100_density", "grn_n6_e9_pos0_sign_ratio", "grn_n6_e9_pos100_center", "grn_n6_e9_pos50_sign_ratio",
                  "grn_n6_e13_pos100_density")


# %% Functions
def matrices_of(network_set, cycle_sizes):
    """The network files of a set, always in the same order."""
    if network_set == "cycle_networks":
        return [INPUT_FOLDER / network_set / f"cycle_g{n}.txt" for n in cycle_sizes]
    files = sorted((INPUT_FOLDER / network_set).glob("grn_*.txt"))
    if network_set == "six_gene_random_networks":
        files = [f for f in files if f.stem.rsplit("_network", 1)[0] in SIX_GENE_TYPES]
    return files


def all_simulations(settings):
    """(network file, output folder, label) of every simulation, in the order of the task numbers."""
    simulations = []
    for network_set in settings["sets"]:
        for matrix in matrices_of(network_set, settings["cycle_sizes"]):
            for replicate in range(settings["n_replicates"]):
                if network_set == "cycle_networks":
                    name = matrix.stem.replace("cycle_", "cyclic_")
                    folder, label = name, f"{name}_replicate_{replicate}"
                else:
                    folder, label = network_set, f"{matrix.stem}_replicate{replicate}"
                simulations.append((matrix, Path(settings["output_root"]) / folder, label))
    return simulations


def finished(folder, label):
    """True if the table of this simulation exists."""
    return any(folder.glob(f"df_{label}_*_{label}_*.csv"))


def simulate(matrix, folder, label, settings):
    """Run one simulation with the TwINFER simulator."""
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    set_num_threads(settings["threads"])
    n_genes, _ = read_input_matrix(str(matrix))
    config = {
        "n_cells": settings["n_clones"],
        "simulation_time_before_division": settings["burnin_hours"],
        "twin_simulation_time_after_division": settings["twin_hours"],
        "twin_measurement_resolution": settings["twin_resolution_hours"],
        "path_to_connectivity_matrix": str(matrix),
        "param_csv": str(INPUT_FOLDER / "parameters.csv"),
        "rows_to_use": [[0] * n_genes],
        "output_folder": str(folder),
        "log_file": str(folder / "logs" / f"{matrix.stem}.jsonl"),
        "type": label,
        "combinatorial_interaction_type": "additive",
        "number_of_parallel_parameters": 1,
        "number_of_cores_per_parameter": settings["threads"],
        "log_pi_on": False,
        "save_before_division": False,
    }
    print(f"{label}: {n_genes} genes, {settings['n_clones']} clones", flush=True)
    print(f"{label}: written to {process_param_set([0] * n_genes, label, config)}", flush=True)


def main():
    """List the simulations, or run one of them."""
    arguments = sys.argv[1:]
    file = next((a for a in arguments if a.endswith(".json")), Path(__file__).with_name("simulation_settings.json"))
    settings = read_json_settings(file)
    simulations = all_simulations(settings)
    task = next((a for a in arguments if not a.endswith(".json")), "list")
    if task == "list":
        for i, (_, folder, label) in enumerate(simulations):
            print(i, folder.name, label, "done" if finished(folder, label) else "", sep="\t")
        return
    matrix, folder, label = simulations[int(task)]
    if finished(folder, label):
        print(f"{label}: already done")
    else:
        simulate(matrix, folder, label, settings)


# %% Main
if __name__ == "__main__":
    main()
