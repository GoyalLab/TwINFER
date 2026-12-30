"""Twin cross-correlation matrices of the six causal_direction_inference scenarios.

Makes  : one row per scenario x replicate with the correlations between X(t1), Y(t1) and X(t2), Y(t2)
Input  : simulation_data/<scenario>.tar.gz, and the table of score_causal_scenarios.py (run that first)
Output : analysis_data/twin_cross_correlation_matrices.csv
Design : clone split of score_causal_scenarios.py. X(t1)-X(t2) and Y(t1)-Y(t2) are Spearman correlations over the 6,000 cross pairs, computed here;
         the other correlations are taken from the table. The script stops if it does not reproduce rho_dag_xy and rho_dag_yx of the table.
Run    : python3 twin_cross_correlation_matrices.py [--replicates 0-99] [--jobs 8] [--simulation-dir DIR] [--z-table CSV] [--out CSV]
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
from twin_cross_correlation_z_scores import load_replicates  # reader of the 12,000-clone replicates
from twinfer.simulation.sample_cells import split_clones

# %% Settings
REPLICATES = {}  # {scenario: {p: table}}, filled in main() before the workers start


# %% Functions
def one(job):
    """Spearman correlations between the two times of one 12,000-clone replicate: rho between X(t1) and X(t2) and between Y(t1) and Y(t2), plus the two cross-gene correlations as a check against the package. Returns one row."""
    _, scenario, p, t1, t2, split = job
    table = REPLICATES[scenario][p]
    rows_t1 = table[table["time_step"] == t1].set_index(["clone_id", "replicate"])
    rows_t2 = table[table["time_step"] == t2].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_t1.index.get_level_values(0)) & set(rows_t2.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + p)
    _, _, cross = split_clones(both, split, rng)
    sister_t1 = rng.randint(1, 3, len(cross))
    a = rows_t1.reindex(list(zip(cross, sister_t1)))[GENES].to_numpy(float)
    b = rows_t2.reindex(list(zip(cross, 3 - sister_t1)))[GENES].to_numpy(float)
    return dict(scenario=scenario, replicate=p, rho_dag_xx=spearmanr(a[:, 0], b[:, 0])[0], rho_dag_yy=spearmanr(a[:, 1], b[:, 1])[0],
                check_rho_dag_xy=spearmanr(a[:, 0], b[:, 1])[0], check_rho_dag_yx=spearmanr(a[:, 1], b[:, 0])[0])


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
    analysis_data = os.path.join(figure_data, "analysis_data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", default="0-99", help="replicates to use, e.g. 0-99 or 5")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--z-table", default=os.path.join(analysis_data, "twin_cross_correlation_z_scores.csv"))
    ap.add_argument("--out", default=os.path.join(analysis_data, "twin_cross_correlation_matrices.csv"))
    a = ap.parse_args()
    lo, hi = a.replicates.split("-") if "-" in a.replicates else (a.replicates, a.replicates)
    # read every needed replicate once, one process per archive
    wanted = range(int(lo), int(hi) + 1)
    with mp.Pool(min(a.jobs, len(SCENARIOS))) as pool:
        REPLICATES.update(pool.map(load_replicates, [(a.simulation_dir, s, set(wanted), tuple(a.time_points)) for s in SCENARIOS], chunksize=1))
    print(f"read {len(wanted)} replicates of each of {len(SCENARIOS)} scenarios from {a.simulation_dir}")
    jobs = [(a.simulation_dir, s, p, *a.time_points, a.split) for p in wanted for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        mine = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    z = pd.read_csv(a.z_table)[["scenario", "replicate", "rho_t1", "rho_t2", "rho_dag_xy", "rho_dag_yx"]]
    table = mine.merge(z, on=["scenario", "replicate"], how="left")
    assert np.allclose(table["check_rho_dag_xy"], table["rho_dag_xy"]) and np.allclose(table["check_rho_dag_yx"], table["rho_dag_yx"]), \
        "recomputed cross group does not reproduce rho_dag in the z-score table"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.drop(columns=["check_rho_dag_xy", "check_rho_dag_yx"]).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows; rho_dag reproduced exactly")
