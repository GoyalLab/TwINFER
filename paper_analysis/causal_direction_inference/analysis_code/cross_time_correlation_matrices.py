"""Cross-time correlation matrices of the six causal_direction_inference scenarios.

Makes  : one row per scenario x system with the correlations between A(t1), B(t1) and A(t2), B(t2)
Input  : simulation_data/merged_12k/<scenario>.tar.gz, and the table of score_causal_scenarios.py (run that first)
Output : analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv
Design : clone split of score_causal_scenarios.py. A(t1)-A(t2) and B(t1)-B(t2) are Spearman correlations over the 6,000 cross pairs, computed here;
         the other correlations are taken from the table. The script stops if it does not reproduce rho_dag_xy and rho_dag_yx of the table.
Run    : python cross_time_correlation_matrices.py [--reps 0-199] [--jobs 8] [--simulation-dir DIR] [--z-table CSV] [--out CSV]
"""
# %% Imports
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores import SCENARIOS, GENES
from twin_cross_correlation_z_scores import load_merged_systems, MERGED_FOLDER  # reader of the 12,000-clone systems
from twinfer.simulation.sample_cells import split_clones

# %% Settings
SYSTEMS = {}  # {scenario: {p: table}}, filled in main() before the workers start


# %% Functions
def one(job):
    """Cross-time Spearman correlations of one 12,000-clone system: rho between X(t_a) and X(t_b) and between Y(t_a) and Y(t_b), plus the two cross-gene correlations as a check against the package. Returns one row."""
    sim_dir, scenario, p, t_a, t_b, split = job
    table = SYSTEMS[scenario][p]
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + p)
    _, _, cross = split_clones(both, split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    a = rows_a.reindex(list(zip(cross, sister_a)))[GENES].to_numpy(float)
    b = rows_b.reindex(list(zip(cross, 3 - sister_a)))[GENES].to_numpy(float)
    return dict(scenario=scenario, rep=p, rho_AA_cross=spearmanr(a[:, 0], b[:, 0])[0], rho_BB_cross=spearmanr(a[:, 1], b[:, 1])[0],
                check_rho_dag_xy=spearmanr(a[:, 0], b[:, 1])[0], check_rho_dag_yx=spearmanr(a[:, 1], b[:, 0])[0])


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
    merged = os.path.join(figure_data, "analysis_data", "merged_12k_100systems")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-199", help="source replicate range; merged systems p = 0..(n/2 - 1)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--z-table", default=os.path.join(merged, "twin_cross_correlation_z_scores_12k.csv"))
    ap.add_argument("--out", default=os.path.join(merged, "cross_time_correlation_matrices_12k.csv"))
    a = ap.parse_args()
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    n_systems = (int(hi) - int(lo) + 1) // 2
    # read every needed system once, one process per archive
    wanted = set(range(int(lo) // 2, int(lo) // 2 + n_systems))
    with mp.Pool(min(a.jobs, len(SCENARIOS))) as pool:
        SYSTEMS.update(pool.map(load_merged_systems, [(a.simulation_dir, s, wanted, tuple(a.time_points)) for s in SCENARIOS], chunksize=1))
    print(f"read {len(wanted)} systems of each of {len(SCENARIOS)} scenarios from {os.path.join(a.simulation_dir, MERGED_FOLDER)}")
    jobs = [(a.simulation_dir, s, p, *a.time_points, a.split) for p in range(int(lo) // 2, int(lo) // 2 + n_systems) for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        mine = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    z = pd.read_csv(a.z_table)[["scenario", "rep", "rho_ta", "rho_tb", "rho_dag_xy", "rho_dag_yx"]]
    table = mine.merge(z, on=["scenario", "rep"], how="left")
    assert np.allclose(table["check_rho_dag_xy"], table["rho_dag_xy"]) and np.allclose(table["check_rho_dag_yx"], table["rho_dag_yx"]), \
        "recomputed cross group does not reproduce rho_dag in the z-score table"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.drop(columns=["check_rho_dag_xy", "check_rho_dag_yx"]).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows; rho_dag reproduced exactly")
