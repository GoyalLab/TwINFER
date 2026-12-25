"""Cross-time correlation z-scores (z_dag) of the single-state parameter-scan systems, for direction inference.

Figure   : parameter_scan (direction ROC: X -> Y and X -| Y, twin pairs against random pairs).
Used for : analysis_code/roc_of_direction_z_scores.py -> plot_code/plot_roc_panels.py (roc_direction.pdf).

Input    : final_figure_data/parameter_scan/simulation_data/parameter_scan_complete/<topology>/df_row_*.csv.gz, one single-state simulation
           per parameter set (6,000 twin pairs: clone_id, replicate 1 and 2 = the two sisters, time_step 1 and 20, gene_1_mRNA, gene_2_mRNA).
           Topologies: A_to_B (gene_1 -> gene_2) and A_rep_B (gene_1 -| gene_2) by default.
Design   : t_a = 1 h and t_b = 20 h after division. The twin pairs of a system are split into 1500 twin pairs measured at t_a, 1500 twin pairs
           measured at t_b and a cross group of 3000 (one sister measured at t_a, the other at t_b); 1:2:1 in the order t_a : cross : t_b. Computed by
           twinfer.inference.covariance_decomposition_z_scores.infer_with_twinfer (two time points) after sample_cells_once (split (twins at t_a, twins at t_b, cross) = (1, 1, 2)):
             z_dag_xy  cross-time correlation X(t_a) with Y(t_b)   (the true direction: gene_1 regulates gene_2)
             z_dag_yx  cross-time correlation Y(t_a) with X(t_b)   (the opposite direction)
             delta, z_gamma, p_delta  asymmetry |rho_dag_xy| - |rho_dag_yx|, its z-score and p-value from the permutation null (--n-permutations, default 1000)
Random pairs (control): with --break-twins the twin structure is destroyed before the analysis: the second sister of each clone, at
           both time steps, is replaced by the second sister of another clone (random permutation of the clones without fixed points,
           seed 12345; the same permutation for both genes and both time points), so the cross group no longer contains cells of one clone.
Output   : analysis_data/twin_cross_correlation_z_scores.csv (twin pairs) or ..._random_pairs.csv (--break-twins), one row per system:
           topology, set_id, file, N_a, N_b, N_cross, z_dag_xy, z_dag_yx, rho_dag_xy, rho_dag_yx, z_rho_ta, z_rho_tb, z_rho_s_tb, z_rho_Delta_tb, delta, z_gamma, p_delta,
           inference_scenario_tb (1 no regulation, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity; thresholds 1.96 / 1.96 / 1.96,
           no multiple-testing correction; z_rho_s and z_rho_Delta come from the 1500 twin pairs at t_b, z_rho from all 4500 clones at t_b)
           A system in which a gene has no variance in the cross group gets empty statistics.
Two-state systems (--two-state): the same analysis for the two-state systems of input_folder/two_state_pairs_<topology>.csv (columns file1,
           file2; simulation_data/parameter_scan_minimal/<topology>/): the twin pairs with the lower half of the sorted clone ids come from file1,
           the upper half from file2, at both time steps. Default topologies A_B (no link), A_to_B, A_rep_B. Output
           analysis_data/twin_cross_correlation_z_scores_two_state.csv (columns file1, file2 instead of set_id, file). It shows how often both
           cross-time z-scores are significant when there is one edge (or none) but several states.
Usage    : python twin_cross_correlation_z_scores.py [--topologies A_to_B A_rep_B] [--jobs 8] [--limit 50] [--break-twins] [--two-state]
                  [--split 1 1 2] [--n-permutations 1000] [--simulation-dir DIR] [--pairs-dir DIR] [--out CSV]
           --limit n only processes the first n files of each topology (for testing).
Requires : numpy, pandas (the twinfer-code environment).
"""
# %% Imports
import sys
import argparse
import multiprocessing as mp
import os
import re

import numpy as np
import pandas as pd

from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once

# %% Settings
TOPOLOGIES = ["A_to_B", "A_rep_B"]
TIME_POINTS = [1, 20]
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
SEED_BREAK = 12345
KEEP = ["N_a", "N_b", "N_cross", "z_dag_xy", "z_dag_yx", "rho_dag_xy", "rho_dag_yx", "z_rho_ta", "z_rho_tb", "z_rho_s_tb", "z_rho_Delta_tb", "inference_scenario_tb", "delta", "z_gamma", "p_delta"]
BREAK_TWINS = False                 # set from --break-twins in the main block; inherited by the worker processes
SPLIT = (1, 1, 2)
SEED_SPLIT = 101010                                          # seed of the split, and of the permutations
N_PERMUTATIONS = 1000


# %% Functions
def derangement(n, seed):
    """Random permutation of range(n) without fixed points."""
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(n)
    while (permutation == np.arange(n)).any():
        permutation = rng.permutation(n)
    return permutation


def cross_time_row(table):
    """Cross-time statistics of one system (table: clone_id, replicate, time_step, genes); with BREAK_TWINS the twin pairing is destroyed first."""
    if BREAK_TWINS:                                             # sister 2 of clone c is taken from clone permutation[c], at both time steps
        clones = np.sort(table.clone_id.unique())
        mapping = dict(zip(clones, clones[derangement(len(clones), SEED_BREAK)]))
        second = table.replicate == 2
        table.loc[second, "clone_id"] = table.loc[second, "clone_id"].map(mapping)
    cells = sample_cells_once(table, TIME_POINTS, split=SPLIT, seed=SEED_SPLIT)                   # every cell measured once
    result = infer_with_twinfer(cells, GENES, time_points=TIME_POINTS, seed=SEED_SPLIT, n_permutations=N_PERMUTATIONS, correction="none")
    return result.iloc[0][KEEP].to_dict()


def read_system(path):
    """Read the columns of one simulated system that the analysis uses (clone_id, replicate, time_step and the genes)."""
    return pd.read_csv(path, usecols=["clone_id", "replicate", "time_step"] + GENES)


def analyse(job):
    """Row of cross-time statistics for one simulation file; job = (topology, path)."""
    topology, path = job
    name = os.path.basename(path)
    row = dict(topology=topology, set_id=int(re.match(r"df_row_(\d+)_", name).group(1)) // 3, file=name)
    return {**row, **cross_time_row(read_system(path))}


def analyse_two_state(job):
    """Row for a two-state system; job = (topology, path of file1, path of file2): lower half of the clone ids from file1, upper half from file2."""
    topology, path1, path2 = job
    table1, table2 = read_system(path1), read_system(path2)
    clones = np.sort(table1.clone_id.unique())
    lower = clones[:len(clones) // 2]
    table = pd.concat([table1[table1.clone_id.isin(lower)], table2[~table2.clone_id.isin(lower)]], ignore_index=True)
    return {"topology": topology, "file1": os.path.basename(path1), "file2": os.path.basename(path2), **cross_time_row(table)}


def safe(job):
    """A file that cannot be read gives an error row instead of stopping the whole run; job = (function, (topology, paths...))."""
    function, payload = job
    try:
        return function(payload)
    except Exception as error:
        return {"topology": payload[0], "file": str(payload[1:]), "error": str(error)}


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "parameter_scan")
    ap = argparse.ArgumentParser()
    ap.add_argument("--topologies", nargs="+", default=None, help="default A_to_B A_rep_B (single-state); A_B A_to_B A_rep_B with --two-state")
    ap.add_argument("--two-state", action="store_true", help="two-state systems of the pair lists instead of single-state simulations")
    ap.add_argument("--pairs-dir", default=os.path.join(figure_data, "input_folder"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first n files of each topology (testing)")
    ap.add_argument("--break-twins", action="store_true", help="random-pair control: destroy the twin structure (see header)")
    ap.add_argument("--n-permutations", type=int, default=1000, help="permutations of the cross group for z_gamma and p_delta")
    ap.add_argument("--split", type=int, nargs=3, default=list(SPLIT), help="twins at t_a : twins at t_b : cross group")
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--out", default=None, help="default analysis_data/twin_cross_correlation_z_scores[_random_pairs].csv")
    args = ap.parse_args()
    BREAK_TWINS, SPLIT, N_PERMUTATIONS = args.break_twins, tuple(args.split), args.n_permutations
    topologies = args.topologies or (["A_B", "A_to_B", "A_rep_B"] if args.two_state else TOPOLOGIES)
    if args.out is None:
        args.out = os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores" + ("_two_state" if args.two_state else "")
                                + ("_random_pairs" if BREAK_TWINS else "") + ".csv")

    jobs = []
    for topology in topologies:
        if args.two_state:
            pairs = pd.read_csv(os.path.join(args.pairs_dir, f"two_state_pairs_{topology}.csv")).head(args.limit)
            minimal = os.path.join(args.simulation_dir, "parameter_scan_minimal", topology)
            jobs += [(analyse_two_state, (topology, os.path.join(minimal, a), os.path.join(minimal, b))) for a, b in zip(pairs.file1, pairs.file2)]
        else:
            folder = os.path.join(args.simulation_dir, "parameter_scan_complete", topology)
            files = sorted(f for f in os.listdir(folder) if f.endswith(".csv.gz"))[:args.limit]
            jobs += [(analyse, (topology, os.path.join(folder, f))) for f in files]
    print(f"{len(jobs)} systems, {args.jobs} processes", flush=True)
    with mp.Pool(args.jobs) as pool:
        rows = pool.map(safe, jobs, chunksize=20)
    table = pd.DataFrame(rows)
    if "error" in table:
        failed = table[table.error.notna()]
        print(f"{len(failed)} systems failed, e.g.\n{failed.head(3).to_string()}")
        table = table[table.error.isna()].drop(columns="error")
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(table)} rows")
