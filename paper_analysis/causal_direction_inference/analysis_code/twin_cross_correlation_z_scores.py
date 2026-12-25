"""Twin covariance decomposition + cross-time correlation z-scores for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (two-gene networks: no interaction, A->B, A-|B, A-|B & B-|A, A-|B & B->A, A->B & B->A).
Used for : box plots of z_rho, z_rho_s, z_rho_Delta (at t1 and t2) and of the cross-time z-scores z_dag_xy, z_dag_yx
           (see plot_code/plot_z_scores_cross_correlation.py).

Input    : the raw simulations (symlinked in final_figure_data/causal_direction_inference/simulation_data/):
             figure_2_simulations_1000/{A_B, A_to_B}                                   (no interaction; A -> B)
             figure_3_1k/{A_rep_B, A_rep_B_B_rep_A, A_rep_B_B_to_A, A_to_B_B_to_A}     (A -| B; A -| B & B -| A; A -| B & B -> A; A -> B & B -> A)
           File names contain "<type>_rep_<n>_<id>.csv"; if a replicate has more than one file the newest is used.
           Columns used: time_step, clone_id, replicate (1, 2 = the two sisters), gene_1_mRNA, gene_2_mRNA.
Output   : analysis_data/twin_cross_correlation_z_scores.csv, one row per scenario x replicate (gene_1 = X, gene_2 = Y), with the columns
           returned by twinfer.inference.covariance_decomposition_z_scores.infer_with_twinfer for two time points
           (statistics at t_a / t_b with the suffix _ta / _tb, then rho_dag_xy, rho_dag_yx, z_dag_xy, z_dag_yx, delta, p_delta).

Design   : two time points t_a = 1 h and t_b = 20 h after division. The twin pairs of each replicate are split into 1500 twin pairs at t_a : 3000 cross pairs : 1500 twin pairs at t_b
           (1:2:1 in the order t_a : cross group : t_b; the `split` argument of sample_cells_once is (twins at t_a, twins at t_b, cross) = (1, 1, 2)):
             - twin pairs measured at t_a  (z_rho, z_rho_s, z_rho_Delta at t_a),
             - twin pairs measured at t_b  (same at t_b),
             - a cross group: one sister measured at t_a, the other at t_b (cross-time correlations z_dag_xy = X(t_a) vs Y(t_b),
               z_dag_yx = Y(t_a) vs X(t_b); delta and its permutation p-value tell the direction).
           No multiple-testing correction (one pre-specified pair per replicate).

Requires : numpy, pandas (the twinfer-code environment, twinfer installed: pip install -e package/).
Runtime  : about 30 s per replicate and scenario (1000 permutations), so 100 replicates x 6 scenarios with --jobs 20 is ~10 min.
Usage    : python twin_cross_correlation_z_scores.py [--reps 0-99] [--jobs 8] [--split 1 1 2] [--time-points 1 20]
                                                      [--simulation-dir DIR] [--out CSV]
           (defaults: final_figure_data/causal_direction_inference/{simulation_data, analysis_data})
"""
# %% Imports
import sys
import argparse
import io
import multiprocessing as mp
import os
import re
import tarfile

import pandas as pd

from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once

# %% Settings
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
N_CLONES = 6000
COLUMNS = ["time_step", "clone_id", "replicate"] + GENES

# scenario name -> (folder relative to simulation_data, type string contained in the file names)
SCENARIOS = {
    "A_B":                  ("figure_2_simulations_1000/A_B", "A_B"),
    "A_to_B":               ("figure_2_simulations_1000/A_to_B", "A_to_B"),
    "A_rep_B":              ("figure_3_1k/A_rep_B", "A_rep_B"),
    "A_and_B_both_repress": ("figure_3_1k/A_rep_B_B_rep_A", "A_and_B_both_repress"),
    "A_rep_B_B_to_A":       ("figure_3_1k/A_rep_B_B_to_A", "A_rep_B_B_to_A"),
    "A_and_B":              ("figure_3_1k/A_to_B_B_to_A", "A_and_B"),
}


# %% Functions
def find_file(sim_dir, scenario, rep):
    """Newest simulation file of this scenario and replicate."""
    folder, kind = SCENARIOS[scenario]
    folder = os.path.join(sim_dir, folder)
    pattern = re.compile(rf"^df_rows_.*_ncells_{N_CLONES}_{kind}_rep_{rep}_[0-9a-f]{{8}}\.csv$")
    files = [f for f in os.listdir(folder) if pattern.match(f)]
    if not files:
        raise FileNotFoundError(f"{scenario} replicate {rep} in {folder}")
    return os.path.join(folder, max(files, key=lambda f: os.path.getmtime(os.path.join(folder, f))))


# %% Run
# The 12,000-clone systems of the 12k analyses (merged_replicates_12k.py, cross_time_correlation_matrix_12k.py):
# simulation_data/merged_12k/<scenario>.tar.gz, made by paper_analysis/merge_simulations_12k.py. Member system_<p>.csv = replicate 2p
# (clones 0-5999) followed by replicate 2p + 1 (clones 6000-11999), all rows and columns; checked identical to the sources (verify_<scenario>.csv).
MERGED_FOLDER = "merged_12k"


def load_merged_systems(job):
    """(simulation dir, scenario, wanted systems p, time points) -> (scenario, {p: table}), table = COLUMNS at the time points, rows in file order.
    One sequential pass over the archive (gzip has no random access); it stops after the last wanted member."""
    sim_dir, scenario, wanted, time_points = job
    path = os.path.join(sim_dir, MERGED_FOLDER, f"{scenario}.tar.gz")
    systems = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members in order, nothing extracted to disk
        for member in tar:
            match = re.search(r"system_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it (~46 MB) into memory first
            table = pd.read_csv(raw, usecols=COLUMNS)
            systems[int(match.group(1))] = table[table["time_step"].isin(time_points)].reset_index(drop=True)
            if len(systems) == len(wanted):
                break
    missing = sorted(set(wanted) - set(systems))
    if missing:
        raise FileNotFoundError(f"{path}: systems {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return scenario, systems


def analyse(job):
    """Score one (scenario, replicate) with ``infer_with_twinfer`` at the two time points; returns the table with scenario and replicate columns."""
    sim_dir, scenario, rep, time_points, split = job
    table = pd.read_csv(find_file(sim_dir, scenario, rep), usecols=COLUMNS)
    table = table[table["time_step"].isin(time_points)]
    cells = sample_cells_once(table, time_points, split=tuple(split), seed=101010 + rep)          # every cell measured once
    result = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + rep, correction="none")
    result.insert(0, "rep", rep)
    result.insert(0, "scenario", scenario)
    return result


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99", help="replicate range, e.g. 0-99 or 5")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2], help="twins at t_a : twins at t_b : cross group (1 1 2 = 1500 : 1500 : 3000 twin pairs)")
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))
    a = ap.parse_args()
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    jobs = [(a.simulation_dir, s, rep, a.time_points, a.split) for rep in range(int(lo), int(hi) + 1) for s in a.scenarios]
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse, jobs, chunksize=1)
    table = pd.concat(results, ignore_index=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")
