"""Replicates 5-9 of the benchmark networks after the k_on_eff fix (supplement eqs. E5-E7), added to replicates 0-4 of simulate_e7_rerun.py.

Purpose : simulations made before the fix used a different model for any gene with 2 or more same-sign regulators.
          This script re-runs those networks with the current package, into a new folder, leaving the old files in place.
Sets    : network_sweep_final   e5, e9 and e13 groups (grn_n6_e5_pos100_density, grn_n6_e9_pos0_sign_ratio,
                                grn_n6_e9_pos100_center, grn_n6_e9_pos50_sign_ratio, grn_n6_e13_pos100_center)
          mixed_network_sweep   every topology with a gene that has 2 or more same-sign regulators
Settings: same as the original runs: 6000 cells, 6000 h before division, 48 h twin window at 1 h resolution, additive,
          parameter row 0 for every gene (input_data/network_sweep/parameters.csv).
          The simulation_before_division file is not written (simulate_e7_rerun.py keeps it for replicate 0).
Input   : input_data/<set>/*.txt
Output  : simulation_data/e7_rerun/<set>/df_<net>_rep<k>_*.csv, logs in simulation_data/e7_rerun/<set>/logs/
Resuming: a (network, replicate) whose output file exists is skipped, so a timed-out task can simply be resubmitted.
Usage   : source env.sh
          python simulate_e7_rerun_reps5to9.py --set network_sweep_final --n_array_jobs 8 --config_index 0 [--dry_run]
Launcher: run_simulate_e7_rerun_reps5to9.sh
Runtime : about 0.6-1 h per network_sweep_final simulation and 0.85 h per mixed_network_sweep simulation on 52 cores.
"""
import argparse
import glob
import os

import numpy as np
from numba import set_num_threads

from twinfer.simulation.gillespie_simulations import process_param_set, read_input_matrix
from twinfer.utils.paths import get_data_root

PROJECT_ROOT = get_data_root().parent
NETWORK_SWEEP_GROUPS = ("grn_n6_e5_pos100_density", "grn_n6_e9_pos0_sign_ratio", "grn_n6_e9_pos100_center",
                        "grn_n6_e9_pos50_sign_ratio", "grn_n6_e13_pos100_center")


def has_shared_regulation(path):
    """True if any gene has 2 or more activators, or 2 or more repressors (self-edges count)."""
    _, matrix = read_input_matrix(path)
    matrix = np.asarray(matrix)
    return bool(((matrix > 0).sum(axis=0) >= 2).any() or ((matrix < 0).sum(axis=0) >= 2).any())


def networks_of_set(name):
    """Input matrices of one set, sorted so that every array task builds the same job list."""
    files = sorted(glob.glob(str(PROJECT_ROOT / "input_data" / name / "*.txt")))
    if name == "network_sweep_final":
        return [f for f in files if os.path.basename(f).rsplit("_rep", 1)[0] in NETWORK_SWEEP_GROUPS]
    return [f for f in files if has_shared_regulation(f)]


def output_exists(folder, label):
    return bool(glob.glob(os.path.join(folder, f"df_{label}_*_{label}_*.csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, choices=["network_sweep_final", "mixed_network_sweep"])
    parser.add_argument("--config_index", type=int, required=True, help="array task index")
    parser.add_argument("--n_array_jobs", type=int, required=True, help="number of array tasks the jobs are split over")
    parser.add_argument("--first_replicate", type=int, default=5)
    parser.add_argument("--n_replicates", type=int, default=5)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    parser.add_argument("--output_root", default=str(PROJECT_ROOT / "simulation_data" / "e7_rerun"))
    parser.add_argument("--dry_run", action="store_true", help="list this task's simulations and exit")
    parser.add_argument("--limit", type=int, default=None, help="test: run only the first N simulations of this task")
    parser.add_argument("--n_cells", type=int, default=6000, help="test only; the original runs use 6000")
    parser.add_argument("--burnin_hours", type=int, default=6000, help="test only; the original runs use 6000")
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
            "n_cells": args.n_cells,
            "simulation_time_before_division": args.burnin_hours,
            "twin_simulation_time_after_division": 48,
            "twin_measurement_resolution": 1,
            "path_to_connectivity_matrix": path,
            "param_csv": str(PROJECT_ROOT / "input_data" / "network_sweep" / "parameters.csv"),
            "rows_to_use": [[0] * n_genes],
            "output_folder": folder,
            "log_file": os.path.join(folder, "logs", f"{net}.jsonl"),
            "type": label,
            "combinatorial_interaction_type": "additive",
            "number_of_parallel_parameters": 1,
            "number_of_cores_per_parameter": args.threads,
            "log_pi_on": False,
            "save_before_division": False,
        }
        print(f"{label}: starting ({n_genes} genes, {args.threads} threads)", flush=True)
        print(f"{label}: done -> {process_param_set([0] * n_genes, label, config)}", flush=True)


if __name__ == "__main__":
    main()
