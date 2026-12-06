"""Simulate a directed cycle of n genes (n = 3, 4, 5, 6, ...) from its connectivity matrix: replicate simulations with twin pairs.

One script for every cycle size: the number of genes is read from --input_matrix (input_folder/cycle_networks/cycle_g3.txt ... cycle_g6.txt: signed matrix, rows = regulators,
columns = targets, gene i activates gene i+1 and the last gene activates the first; no self-edges).
Settings: 6000 clones (twin pairs), 48 h twin window at 1 h resolution, parameter row 0 for every gene (input_folder/parameters.csv).
          Hours before division: 1000 h for 3, 4 and 5 genes and 6000 h for 6 genes (the settings of the simulations used in the analysis), set with --burnin_hours.
          Every gene has a single regulator, so the combination rule of several regulators plays no role.
Output  : <output_root>/cyclic_g<n>/df_rows_*_cyclic_g<n>_rep_<k>_*.csv (k = replicate), logs in <output_root>/cyclic_g<n>/logs/
Resuming: a replicate whose output file exists is skipped.
Usage   : source env.sh
          python simulate_cyclic_networks.py --input_matrix final_figure_data/benchmarks/synthetic_network/input_folder/cycle_networks/cycle_g3.txt [--n_replicates 10] [--replicate K] [--dry_run]
          --replicate K runs only replicate K (one array task per replicate); without it all replicates run one after the other.
          Launcher: run_simulate_cyclic_networks.sh (one array task per cycle size)
Runtime : minutes per replicate for 3 to 5 genes on 52 cores
Requires: twinfer, numba
"""
import argparse
import glob
import os

import numpy as np
from numba import set_num_threads

from twinfer.simulation.gillespie_simulations import process_param_set, read_input_matrix
from twinfer.utils.paths import get_data_root

PROJECT_ROOT = get_data_root().parent
INPUT_FOLDER = PROJECT_ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "input_folder"


def output_exists(folder, label):
    return bool(glob.glob(os.path.join(folder, f"df_*_{label}_*.csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_matrix", required=True, help="connectivity matrix of the cycle, e.g. input_folder/cycle_networks/cycle_g3.txt")
    parser.add_argument("--n_replicates", type=int, default=10)
    parser.add_argument("--first_replicate", type=int, default=0)
    parser.add_argument("--replicate", type=int, default=None, help="run only this replicate")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    # parser.add_argument("--output_root", default=str(PROJECT_ROOT / "simulation_data" / "cyclic_networks"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--output_root", default=str(PROJECT_ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data"))   # cyclic_g<n>/ inside
    parser.add_argument("--dry_run", action="store_true", help="list the replicates and exit")
    parser.add_argument("--n_clones", type=int, default=6000, help="clones = twin pairs = cells before division; test only, the runs use 6000")
    parser.add_argument("--burnin_hours", type=int, default=None, help="hours before division; default 1000 (3-5 genes) or 6000 (6 genes)")
    parser.add_argument("--twin_hours", type=int, default=48, help="test only; the runs use 48")
    args = parser.parse_args()

    n_genes, matrix = read_input_matrix(args.input_matrix)
    matrix = np.asarray(matrix)
    assert (np.count_nonzero(matrix, axis=0) == 1).all() and (np.count_nonzero(matrix, axis=1) == 1).all(), f"{args.input_matrix} is not a single directed cycle"
    name = f"cyclic_g{n_genes}"
    burnin_hours = args.burnin_hours if args.burnin_hours is not None else (6000 if n_genes == 6 else 1000)
    folder = os.path.join(args.output_root, name)
    replicates = [args.replicate] if args.replicate is not None else range(args.first_replicate, args.first_replicate + args.n_replicates)
    print(f"{name}: {n_genes} genes, {burnin_hours} h before division, replicates {list(replicates)}", flush=True)
    if args.dry_run:
        for rep in replicates:
            print(" ", f"{name}_rep_{rep}", "(exists)" if output_exists(folder, f"{name}_rep_{rep}") else "")
        return

    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    set_num_threads(args.threads)
    for rep in replicates:
        label = f"{name}_rep_{rep}"
        if output_exists(folder, label):
            print(f"{label}: exists, skipped", flush=True)
            continue
        config = {
            "n_cells": args.n_clones,
            "simulation_time_before_division": burnin_hours,
            "twin_simulation_time_after_division": args.twin_hours,
            "twin_measurement_resolution": 1,
            "path_to_connectivity_matrix": args.input_matrix,
            # "param_csv": str(PROJECT_ROOT / "input_data" / "network_sweep" / "parameters.csv"),   [2026-11-08 replaced: copy in input_folder]
            "param_csv": str(INPUT_FOLDER / "parameters.csv"),
            "rows_to_use": [[0] * n_genes],
            "output_folder": folder,
            "log_file": os.path.join(folder, "logs", f"{name}.log"),
            "type": label,
            "combinatorial_interaction_type": "additive",
            "number_of_parallel_parameters": 1,
            "number_of_cores_per_parameter": args.threads,
        }
        print(f"{label}: starting ({args.n_clones} clones, {args.threads} threads)", flush=True)
        print(f"{label}: done -> {process_param_set([0] * n_genes, label, config)}", flush=True)


if __name__ == "__main__":
    main()
