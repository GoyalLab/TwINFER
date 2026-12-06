"""Simulate the synthetic benchmark networks with 6,000 clones (twin pairs) each: 10 simulation replicates per network configuration.

Sets    : six_gene_random_networks   15 topologies, 5 groups x 3 replicate networks (grn_n6_e5_pos100_density, grn_n6_e9_pos0_sign_ratio, grn_n6_e9_pos100_center,
                                grn_n6_e9_pos50_sign_ratio, grn_n6_e13_pos100_density)
          cycle_chain_autoreg_networks   all 48 topologies (16 types x 3 networks). In the 12 topologies without a gene that has two or more regulators of the same sign (all without
                                self-regulation) the way several regulators are combined plays no role.
Settings: 6000 clones, 6000 h before division, 48 h twin window at 1 h resolution, additive combination of regulators, parameter row 0 for every gene
          (input_folder/parameters.csv). The pre-division state is written only for replicate 0 of each network, and only if it fails the steady-state check.
Input   : final_figure_data/benchmarks/synthetic_network/input_folder/<set>/grn_*.txt   (signed connectivity matrices, one file per network; made in generating_networks.ipynb) and input_folder/parameters.csv
Output  : final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/<set>/df_<network>_rep<k>_*.csv, logs in .../<set>/logs/
Resuming: a (network, replicate) whose output file exists is skipped, so a timed-out task can simply be resubmitted.
Usage   : source env.sh
          python simulate_network_configurations_6k_clones.py --set six_gene_random_networks --n_array_jobs 8 --config_index 0 [--dry_run]
          The simulations of a set are split over --n_array_jobs array tasks (task i takes every n_array_jobs-th simulation); launcher: run_simulate_network_configurations_6k_clones.sh
Runtime : about 0.6-1 h per six_gene_random_networks simulation and 0.85 h per cycle_chain_autoreg_networks simulation on 52 cores (the 6-gene ones are faster).
Requires: twinfer, numba
"""
import argparse
import glob
import os

from numba import set_num_threads

from twinfer.simulation.gillespie_simulations import process_param_set, read_input_matrix
from twinfer.utils.paths import get_data_root

PROJECT_ROOT = get_data_root().parent
INPUT_FOLDER = PROJECT_ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "input_folder"      # six_gene_random_networks/, cycle_chain_autoreg_networks/, cycle_networks/, parameters.csv
NETWORK_SWEEP_GROUPS = ("grn_n6_e5_pos100_density", "grn_n6_e9_pos0_sign_ratio", "grn_n6_e9_pos100_center",
                        "grn_n6_e9_pos50_sign_ratio", "grn_n6_e13_pos100_density")


def networks_of_set(name):
    """Input matrices of one set, sorted so that every array task builds the same job list."""
    # files = sorted(glob.glob(str(PROJECT_ROOT / "input_data" / name / "*.txt")))   [2026-11-08 replaced: the matrices moved to final_figure_data/.../input_folder]
    files = sorted(glob.glob(str(INPUT_FOLDER / name / "grn_*.txt")))
    if name == "six_gene_random_networks":
        return [f for f in files if os.path.basename(f).rsplit("_rep", 1)[0] in NETWORK_SWEEP_GROUPS]
    return files


def output_exists(folder, label):
    return bool(glob.glob(os.path.join(folder, f"df_{label}_*_{label}_*.csv")))


def main(sets=("six_gene_random_networks", "cycle_chain_autoreg_networks"), n_clones=6000, output_name="network_configurations_6k_clones", save_replicate_0_before_division=True,
         description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, choices=list(sets))
    parser.add_argument("--config_index", type=int, required=True, help="array task index")
    parser.add_argument("--n_array_jobs", type=int, required=True, help="number of array tasks the simulations are split over")
    parser.add_argument("--first_replicate", type=int, default=0)
    parser.add_argument("--n_replicates", type=int, default=10)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    # parser.add_argument("--output_root", default=str(PROJECT_ROOT / "simulation_data" / output_name))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--output_root", default=str(PROJECT_ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data" / output_name))
    parser.add_argument("--dry_run", action="store_true", help="list this task's simulations and exit")
    parser.add_argument("--limit", type=int, default=None, help="test: run only the first N simulations of this task")
    parser.add_argument("--n_clones", type=int, default=n_clones, help=f"clones = twin pairs = cells before division; test only, the runs use {n_clones}")
    parser.add_argument("--burnin_hours", type=int, default=6000, help="test only; the runs use 6000")
    parser.add_argument("--twin_hours", type=int, default=48, help="test only; the runs use 48")
    args = parser.parse_args()

    networks = networks_of_set(args.set)
    jobs = [(path, rep) for path in networks for rep in range(args.first_replicate, args.first_replicate + args.n_replicates)]
    task_jobs = jobs[args.config_index::args.n_array_jobs]
    folder = os.path.join(args.output_root, args.set)
    print(f"{args.set}: {len(networks)} networks x {args.n_replicates} replicates = {len(jobs)} simulations; "
          f"task {args.config_index}/{args.n_array_jobs} has {len(task_jobs)}", flush=True)
    if args.dry_run:
        for path, rep in task_jobs:
            print(" ", os.path.basename(path), f"rep{rep}", "(exists)" if output_exists(folder, f"{os.path.basename(path)[:-4]}_rep{rep}") else "")
        return

    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    set_num_threads(args.threads)
    for path, rep in task_jobs[:args.limit]:
        net = os.path.basename(path)[:-4]
        label = f"{net}_rep{rep}"
        if output_exists(folder, label):
            print(f"{label}: exists, skipped", flush=True)
            continue
        n_genes, _ = read_input_matrix(path)
        config = {
            "n_cells": args.n_clones,
            "simulation_time_before_division": args.burnin_hours,
            "twin_simulation_time_after_division": args.twin_hours,
            "twin_measurement_resolution": 1,
            "path_to_connectivity_matrix": path,
            # "param_csv": str(PROJECT_ROOT / "input_data" / "network_sweep" / "parameters.csv"),   [2026-11-08 replaced: copy in input_folder]
            "param_csv": str(INPUT_FOLDER / "parameters.csv"),
            "rows_to_use": [[0] * n_genes],
            "output_folder": folder,
            "log_file": os.path.join(folder, "logs", f"{net}.jsonl"),
            "type": label,
            "combinatorial_interaction_type": "additive",
            "number_of_parallel_parameters": 1,
            "number_of_cores_per_parameter": args.threads,
            "log_pi_on": False,
            "save_before_division": "if_not_steady" if (rep == 0 and save_replicate_0_before_division) else False,
        }
        print(f"{label}: starting ({n_genes} genes, {args.n_clones} clones, {args.threads} threads)", flush=True)
        print(f"{label}: done -> {process_param_set([0] * n_genes, label, config)}", flush=True)


if __name__ == "__main__":
    main()
