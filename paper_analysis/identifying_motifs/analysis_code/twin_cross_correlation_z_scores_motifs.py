"""Twin covariance decomposition + cross-time correlation z-scores for the three triplet motifs (all three gene pairs each).

Figure   : identifying_motifs (fan-out, feed-forward loop, regulated mutual; genes 1, 2, 3).
           Connectivity (regulator -> target):  fan_out 1->2, 1->3 | feed_forward 1->2, 1->3, 2->3 | mutual_regulation 1->2, 1->3, 2->3, 3->2.
Used for : box plots of z_rho, z_rho_s, z_rho_Delta (twin pairs at t2) and of the cross-time z-scores z_dag_xy, z_dag_yx per gene pair
           (see plot_code/plot_z_scores_motifs.py).

Input    : raw simulations, 100 replicates per motif (6000 clones, 48 h twins, median parameter row 0; file names "<type>_<rep>_<id>.csv",
           newest file is used if a replicate has more than one):
             fan_out           final_figure_data/identifying_motifs/simulation_data/fan_out_6k   (Fan_out_0; no gene has two regulators of one sign, so it was not re-run)
             feed_forward      final_figure_data/identifying_motifs/simulation_data/feed_forward_mutual_regulation_6k   (Feed_forward_1; re-simulated with the corrected k_on_eff = max(0, k_on + sum(sign * k_add * H / n_same_sign)))
             mutual_regulation final_figure_data/identifying_motifs/simulation_data/feed_forward_mutual_regulation_6k   (Mutual_regulation_2; same)
             moved there from simulation_data/figure_4/1k_per_motif_v2 and simulation_data/e7_rerun/motifs (those paths are now links)
           Columns used: time_step, clone_id, replicate, gene_1_mRNA, gene_2_mRNA, gene_3_mRNA.
Output   : analysis_data/twin_cross_correlation_z_scores_motifs.csv, one row per motif x replicate x gene pair
           (columns of twinfer.inference.covariance_decomposition_z_scores.infer_with_twinfer for two time points, plus motif, rep).

Design   : same as causal_direction_inference: t_a = 1 h, t_b = 20 h, twin pairs split 1500 : 1500 : 3000 (twins at t_a : twins at t_b : cross group),
           no multiple-testing correction.

All clones: --time-points 20 scores all 6000 twin pairs at t2 (single time point, no cross group, no z_dagger) and writes
           analysis_data/twin_z_scores_motifs_all_clones.csv (columns z_rho, z_rho_s, z_rho_Delta without suffix).

Requires : the twinfer-code environment (source env.sh).
Usage    : python twin_cross_correlation_z_scores_motifs.py [--reps 0-99] [--jobs 16] [--motifs ...] [--out CSV]
"""
# %% Imports
import sys
import argparse
import multiprocessing as mp
import os
import re

import pandas as pd

from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once

# %% Settings
GENES = ["gene_1_mRNA", "gene_2_mRNA", "gene_3_mRNA"]
COLUMNS = ["time_step", "clone_id", "replicate"] + GENES
N_CLONES = 6000

# motif -> (folder relative to the project root, type string in the file names)
# the corrected Feed_forward / Mutual_regulation folder is looked up once: the final name benchmark_networks/motifs when it exists,
# otherwise the current e7_rerun/motifs, so renaming simulation_data/e7_rerun does not break this script.
_PROJECT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
#                             if os.path.isdir(os.path.join(_PROJECT, d))), "simulation_data/e7_rerun/motifs")
SIMULATION_DIR = "final_figure_data/identifying_motifs/simulation_data"
CORRECTED_MOTIF_DIR = f"{SIMULATION_DIR}/feed_forward_mutual_regulation_6k"     # was simulation_data/e7_rerun/motifs (corrected model)
MOTIFS = {
    "fan_out":           (f"{SIMULATION_DIR}/fan_out_6k", "Fan_out_0"),          # was simulation_data/figure_4/1k_per_motif_v2 (fan-out files only)
    "feed_forward":      (CORRECTED_MOTIF_DIR, "Feed_forward_1"),
    "mutual_regulation": (CORRECTED_MOTIF_DIR, "Mutual_regulation_2"),
}


# %% Functions
def find_file(project, motif, rep):
    """Newest simulation file of this motif and replicate."""
    folder, kind = MOTIFS[motif]
    folder = os.path.join(project, folder)
    pattern = re.compile(rf"^df_rows_.*_ncells_{N_CLONES}_{kind}_{rep}_[0-9a-f]{{8}}\.csv$")
    files = [f for f in os.listdir(folder) if pattern.match(f)]
    if not files:
        raise FileNotFoundError(f"{motif} replicate {rep} in {folder}")
    return os.path.join(folder, max(files, key=lambda f: os.path.getmtime(os.path.join(folder, f))))


def analyse(job):
    """Score one (motif, replicate) with ``infer_with_twinfer`` at the two time points; returns the table with motif and replicate columns."""
    project, motif, rep, time_points, split = job
    table = pd.read_csv(find_file(project, motif, rep), usecols=COLUMNS)
    table = table[table["time_step"].isin(time_points)]
    if len(time_points) == 2:                                        # every cell measured once
        table = sample_cells_once(table, time_points, split=tuple(split), seed=101010 + rep)
    result = infer_with_twinfer(table, GENES, time_points=time_points, seed=101010 + rep, correction="none")
    result.insert(0, "rep", rep)
    result.insert(0, "motif", motif)
    return result


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99", help="replicate range, e.g. 0-99 or 5")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs="+", default=[1, 20], help="two values = split design; one value = all clones at that time")
    ap.add_argument("--motifs", nargs="+", default=list(MOTIFS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        name = "twin_cross_correlation_z_scores_motifs.csv" if len(a.time_points) == 2 else "twin_z_scores_motifs_all_clones.csv"
        a.out = os.path.join(project, "final_figure_data", "identifying_motifs", "analysis_data", name)
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    jobs = [(project, m, rep, a.time_points, a.split) for rep in range(int(lo), int(hi) + 1) for m in a.motifs]
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse, jobs, chunksize=1)
    table = pd.concat(results, ignore_index=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")
