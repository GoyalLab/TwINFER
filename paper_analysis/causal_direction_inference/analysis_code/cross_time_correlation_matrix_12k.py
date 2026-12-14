"""Cross-time correlation matrices for the 12,000-clone systems (two replicates merged) of the six causal_direction_inference scenarios.

Figure   : causal_direction_inference, 12k_clones variant (companion of cross_time_correlation_matrix.py, which does the same for 6000 clones).
Input    : default (--source merged): the 12,000-clone systems simulation_data/merged_12k/<scenario>.tar.gz (system p = replicates 2p, 2p + 1;
           --source replicates stacks the raw 6,000-clone files instead, same result) and
           analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv (made by merged_replicates_12k.py) for the same-time correlations.
Design   : replicates 2p and 2p+1 are stacked into one 12,000-clone system (clone ids of the second + 6000), exactly as in merged_replicates_12k.py;
           split 1 : 1 : 2, seed 101010 + p, one sister measured at t1 and the other at t2 (drawn from the same random state), so the cross group
           (6000 clones) is the one behind rho_dag_xy / rho_dag_yx. rho_dag_xy is recomputed here and checked against the z-score table.
           - A(t1)-B(t1) = rho_ta, A(t2)-B(t2) = rho_tb, A(t1)-B(t2) = rho_dag_xy, B(t1)-A(t2) = rho_dag_yx: from the z-score table
           - A(t1)-A(t2), B(t1)-B(t2): Spearman over the cross group, computed here.
Output   : analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv (scenario x merged system p)
Usage    : python cross_time_correlation_matrix_12k.py [--reps 0-199] [--jobs 8]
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
from twin_cross_correlation_z_scores import SCENARIOS, find_file, COLUMNS, GENES
from twin_cross_correlation_z_scores import load_merged_systems, MERGED_FOLDER  # reader of the 12,000-clone systems
from twinfer.inference.covariance_decomposition_z_scores import _split_clones

# %% Settings
SOURCE = "merged"  # --source: merged = simulation_data/merged_12k (default); replicates = stack 2p, 2p+1 here
SYSTEMS = {}  # {scenario: {p: table}}, filled in main() before the workers start


# %% Functions
def one(job):
    """Cross-time Spearman correlations of one 12,000-clone system (two merged 6,000-clone replicates): rho between X(t_a) and X(t_b) and between Y(t_a) and Y(t_b), plus the two cross-gene correlations as a check against the package. Returns one row."""
    sim_dir, scenario, p, t_a, t_b, split = job
    if SOURCE == "merged":  # the stored 12,000-clone system p (= replicates 2p, 2p + 1), already at (t_a, t_b)
        table = SYSTEMS[scenario][p].copy()
    else:
        parts = []
        for k, rep in enumerate((2 * p, 2 * p + 1)):
            t = pd.read_csv(find_file(sim_dir, scenario, rep), usecols=COLUMNS)
            t = t[t["time_step"].isin((t_a, t_b))].copy()
            t["clone_id"] = t["clone_id"] + 6000 * k
            parts.append(t)
        table = pd.concat(parts, ignore_index=True)
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + p)
    _, _, cross = _split_clones(both, split, rng)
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
    ap.add_argument("--source", default="merged", choices=["merged", "replicates"],
                    help="merged = the 12,000-clone systems in <simulation-dir>/merged_12k (default); replicates = stack replicates 2p, 2p+1 of the 6,000-clone files")
    a = ap.parse_args()
    SOURCE = a.source
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    n_systems = (int(hi) - int(lo) + 1) // 2
    if SOURCE == "merged":  # read every needed system once, one process per archive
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
    table.drop(columns=["check_rho_dag_xy", "check_rho_dag_yx"]).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows; rho_dag reproduced exactly")
