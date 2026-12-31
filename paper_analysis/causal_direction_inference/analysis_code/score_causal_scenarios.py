"""z-scores of the six causal_direction_inference scenarios: 100 replicates of 12,000 clones per scenario.

Makes  : one row per scenario x replicate with z_rho, z_rho_s, z_rho_Delta at t1 and t2 and the twin cross-correlations and z-scores
         (rho_dag_xy, rho_dag_yx, z_rho_dag_xy, z_rho_dag_yx; gene_1 = X, gene_2 = Y)
Input  : simulation_data/<scenario>.tar.gz
Output : analysis_data/twin_cross_correlation_z_scores.csv
Design : the clones of a replicate are split at random 1 : 1 : 2 into 3,000 twin pairs at t1 = 1 h, 3,000 twin pairs at t2 = 20 h and 6,000 cross pairs
         (one sister at t1, the other at t2); seed 101010 + replicate; no multiple-testing correction.
Run    : python3 score_causal_scenarios.py [--replicates 0-99] [--jobs 8] [--simulation-dir DIR] [--out-dir DIR]
"""
# %% Imports
import argparse
import multiprocessing as mp
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores import SCENARIOS, GENES
from twin_cross_correlation_z_scores import load_replicates  # reader of the 12,000-clone replicates
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once
# %% Settings
VARIANCE = "exact"  # --variance; set in main(), inherited by the workers
MOTIF_COLUMNS = ["sigma_rho_dag_minus_rho_s_xy", "sigma_rho_dag_minus_rho_s_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"]  # package columns used for the motifs only
INCLUDE_SINGLETONS = False  # --include-singletons: cross sisters also enter the statistics at t1 / t2
REPLICATES = {}  # {scenario: {p: table}}, filled in main() before the workers start (inherited by fork)


# %% Functions
def replicate_table(scenario, p):
    """A copy of the table of replicate ``p`` (12,000 clones, rows at the scored time points), so that no caller changes the shared one."""
    return REPLICATES[scenario][p].copy()


def one(job):
    """Score replicate ``p`` of a scenario with the package (``infer_with_twinfer``); returns its row."""
    _, scenario, p, time_points, split = job
    table = replicate_table(scenario, p)
    cells = sample_cells_once(table, time_points, split=tuple(split), seed=101010 + p)            # every cell measured once
    z = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + p, correction="none", variance=VARIANCE,
                           include_singletons=INCLUDE_SINGLETONS)
    z.insert(0, "replicate", p)
    z.insert(0, "scenario", scenario)
    return z.drop(columns=MOTIF_COLUMNS, errors="ignore")


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    fd = os.path.join(project, "final_figure_data", "causal_direction_inference")
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", default="0-99", help="replicates to score, e.g. 0-99 or 5")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(fd, "simulation_data"))
    ap.add_argument("--out-dir", default=os.path.join(fd, "analysis_data"))
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--include-singletons", action="store_true", help="cross sisters also enter the statistics at t1 / t2 (package option include_singletons)")
    a = ap.parse_args()
    VARIANCE = a.variance; INCLUDE_SINGLETONS = a.include_singletons
    lo, hi = a.replicates.split("-") if "-" in a.replicates else (a.replicates, a.replicates)
    replicates = range(int(lo), int(hi) + 1)
    os.makedirs(a.out_dir, exist_ok=True)
    # read every needed replicate once, one process per archive
    with mp.Pool(min(a.jobs, len(SCENARIOS))) as pool:
        REPLICATES.update(pool.map(load_replicates, [(a.simulation_dir, s, set(replicates), a.time_points) for s in SCENARIOS], chunksize=1))
    print(f"read {len(replicates)} replicates of each of {len(SCENARIOS)} scenarios from {a.simulation_dir}")
    jobs = [(a.simulation_dir, s, p, a.time_points, a.split) for p in replicates for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        res = pool.map(one, jobs, chunksize=1)
    table = pd.concat(res, ignore_index=True)
    table.to_csv(os.path.join(a.out_dir, "twin_cross_correlation_z_scores.csv"), index=False)
    print(f"wrote {len(table)} rows to {a.out_dir}")
