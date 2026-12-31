"""Twin cross-correlation z-scores of the two-gene networks X -> Y and X <-> Y, shown next to the motifs in the extended figure comparison_fan_in.

Figure   : extended_figures / comparison_fan_in (plot_code/plot_comparison_fan_in.py, z_rho_dag_minus_rho_s_motifs.pdf).
Scoring  : infer_with_twinfer on the causal_direction_inference replicates X_to_Y and X_and_Y (gene_1 = X, gene_2 = Y), with the same cells as
           causal_direction_inference/analysis_code/score_causal_scenarios.py: t1 = 1 h, t2 = 20 h, split 1 : 1 : 2, seed 101010 + replicate.
Input    : final_figure_data/causal_direction_inference/simulation_data/{X_to_Y,X_and_Y}.tar.gz (100 replicates of 12,000 clones each).
Output   : final_figure_data/extended_figures/comparison_fan_in/analysis_data/twin_cross_correlation_z_scores_two_gene_networks.csv
           scenario, replicate, sigma_rho_dag_minus_rho_s_xy, sigma_rho_dag_minus_rho_s_yx (jackknife standard error), z_rho_dag_minus_rho_s_xy, z_rho_dag_minus_rho_s_yx.
Usage    : python3 score_two_gene_networks.py [--replicates 0-99] [--jobs 3] [--out CSV]
"""
import argparse
import multiprocessing as mp
import os
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "causal_direction_inference" / "analysis_code"))
from twin_cross_correlation_z_scores import GENES, load_replicates
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once

NETWORKS, TIME_POINTS, SPLIT = ["X_to_Y", "X_and_Y"], [1, 20], (1, 1, 2)
COLUMNS = ["scenario", "replicate", "sigma_rho_dag_minus_rho_s_xy", "sigma_rho_dag_minus_rho_s_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"]
REPLICATES = {}                                                             # {network: {replicate: table}}, inherited by the workers


def score(job):
    """Twin cross-correlation z-scores of one replicate of one network."""
    network, p = job
    cells = sample_cells_once(REPLICATES[network][p], TIME_POINTS, split=SPLIT, seed=101010 + p)
    result = infer_with_twinfer(cells, GENES, time_points=TIME_POINTS, seed=101010 + p, correction="none")
    return result.assign(scenario=network, replicate=p)[COLUMNS]


if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    data = os.path.join(project, "final_figure_data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", default="0-99", help="range of replicates, e.g. 0-99")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(data, "extended_figures", "comparison_fan_in", "analysis_data", "twin_cross_correlation_z_scores_two_gene_networks.csv"))
    a = ap.parse_args()
    first, last = (a.replicates.split("-") * 2)[:2]
    replicates = range(int(first), int(last) + 1)
    simulations = os.path.join(data, "causal_direction_inference", "simulation_data")
    with mp.Pool(min(a.jobs, len(NETWORKS))) as pool:
        REPLICATES.update(pool.map(load_replicates, [(simulations, n, set(replicates), TIME_POINTS) for n in NETWORKS]))
    with mp.Pool(a.jobs) as pool:
        table = pd.concat(pool.map(score, [(n, p) for n in NETWORKS for p in replicates], chunksize=1), ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")
