"""z-scores of the six causal_direction_inference scenarios: 100 systems of 12,000 clones per scenario.

Makes  : one row per scenario x system with z_rho, z_rho_s, z_rho_Delta at t1 and t2 and the cross-time correlations and z-scores
         (rho_dag_xy, rho_dag_yx, z_dag_xy, z_dag_yx; x = A, y = B)
Input  : simulation_data/merged_12k/<scenario>.tar.gz
Output : analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv
Design : the clones of a system are split at random 1 : 1 : 2 into 3,000 twin pairs at t1 = 1 h, 3,000 twin pairs at t2 = 20 h and 6,000 cross pairs
         (one sister at t1, the other at t2); seed 101010 + system; no multiple-testing correction.
         p_delta is not meaningful in this table (only 2 permutations are run).
Run    : python score_causal_scenarios.py [--reps 0-199] [--jobs 8] [--simulation-dir DIR] [--out-dir DIR]
         --reps counts two numbers per system: 0-199 = systems 0-99.
"""
# %% Imports
import argparse
import multiprocessing as mp
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores import SCENARIOS, GENES
from twin_cross_correlation_z_scores import load_merged_systems, MERGED_FOLDER  # reader of the 12,000-clone systems
from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once
# %% Settings
VARIANCE = "exact"  # --variance; set in main(), inherited by the workers
DIRECTION_SCORE_COLUMNS = ["sigma_dir_xy", "sigma_dir_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"]  # package columns used for the motifs only
INCLUDE_SINGLETONS = False  # --include-singletons: cross sisters also enter the statistics at t1 / t2
SYSTEMS = {}  # {scenario: {p: table}}, filled in main() before the workers start (inherited by fork)


# %% Functions
def system_table(scenario, p):
    """A copy of the table of system ``p`` (12,000 clones, rows at the scored time points), so that no caller changes the shared one."""
    return SYSTEMS[scenario][p].copy()


def one(job):
    """Score system ``p`` of a scenario with the package (``infer_with_twinfer``); returns its row."""
    sim_dir, scenario, p, time_points, split, n_perm = job
    table = system_table(scenario, p)
    cells = sample_cells_once(table, time_points, split=tuple(split), seed=101010 + p)            # every cell measured once
    z = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + p, correction="none", n_permutations=n_perm, variance=VARIANCE,
                           include_singletons=INCLUDE_SINGLETONS)
    z.insert(0, "rep", p)
    z.insert(0, "scenario", scenario)
    return z.drop(columns=DIRECTION_SCORE_COLUMNS, errors="ignore")


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    fd = os.path.join(project, "final_figure_data", "causal_direction_inference")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-199", help="replicate range to pair up (2p, 2p+1); 0-199 = systems 0-99 (final)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-permutations", type=int, default=2)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(fd, "simulation_data"))
    ap.add_argument("--out-dir", default=os.path.join(fd, "analysis_data", "merged_12k_100systems"))
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--include-singletons", action="store_true", help="cross sisters also enter the statistics at t_a / t_b (package option include_singletons)")
    a = ap.parse_args()
    VARIANCE = a.variance; INCLUDE_SINGLETONS = a.include_singletons
    lo, hi = (a.reps.split("-") if "-" in a.reps else (a.reps, a.reps))
    pairs = range(int(lo) // 2, (int(hi) + 1) // 2)
    os.makedirs(a.out_dir, exist_ok=True)
    # read every needed system once, one process per archive
    with mp.Pool(min(a.jobs, len(SCENARIOS))) as pool:
        SYSTEMS.update(pool.map(load_merged_systems, [(a.simulation_dir, s, set(pairs), a.time_points) for s in SCENARIOS], chunksize=1))
    print(f"read {len(pairs)} systems of each of {len(SCENARIOS)} scenarios from {os.path.join(a.simulation_dir, MERGED_FOLDER)}")
    jobs = [(a.simulation_dir, s, p, a.time_points, a.split, a.n_permutations) for p in pairs for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        res = pool.map(one, jobs, chunksize=1)
    z12 = pd.concat(res, ignore_index=True)
    z12.to_csv(os.path.join(a.out_dir, "twin_cross_correlation_z_scores_12k.csv"), index=False)
    print(f"wrote {len(z12)} merged systems to {a.out_dir}")
