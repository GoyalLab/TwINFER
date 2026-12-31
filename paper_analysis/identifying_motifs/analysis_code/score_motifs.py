"""z-scores and twin cross-correlations of the three gene pairs of each motif: 100 replicates of 12,000 clones per motif.

Makes  : one row per motif x replicate x gene pair with z_rho, z_rho_s, z_rho_Delta at t1 and t2, the twin cross-correlations and z-scores (rho_dag_xy, ...)
         and z_rho_dag_minus_rho_s_xy / _yx (|rho_dag| - |rho_s| divided by its jackknife standard error)
Input  : simulation_data/<motif>.tar.gz, members <motif>/replicate_<p>.csv
Output : analysis_data/twin_cross_correlation_z_scores_motifs.csv
Design : the clones of a replicate are split at random 1 : 1 : 2 into 3,000 twin pairs at t1 = 1 h, 3,000 twin pairs at t2 = 20 h and 6,000 cross pairs
         (one sister at t1, the other at t2); seed 101010 + replicate; no multiple-testing correction.
Run    : python3 score_motifs.py [--n-replicates 100] [--jobs 8] [--simulation-dir DIR] [--out CSV]
         --time-points 20 scores all 12,000 twin pairs at t2 instead (no cross pairs) -> analysis_data/twin_z_scores_motifs_all_clones.csv
"""
# %% Imports
import argparse
import multiprocessing as mp
import io
import os
import re
import sys
import tarfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores_motifs import MOTIFS, COLUMNS, GENES
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once
# %% Settings
VARIANCE = "exact"  # --variance; set in main(), inherited by the workers
INCLUDE_SINGLETONS = False  # --include-singletons: cross sisters also enter the statistics at t1 / t2
REPLICATES = {}                        # {motif: {p: table}}, filled in main() before the workers start (inherited by fork)


# %% Functions
def load_replicates(job):
    """(folder of the archives, motif, wanted replicates p, time points) -> (motif, {p: table at the time points}); one sequential pass."""
    folder, motif, wanted, time_points = job
    path = os.path.join(folder, f"{motif}.tar.gz")
    replicates = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members in order, nothing extracted to disk
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it into memory first
            table = pd.read_csv(raw, usecols=COLUMNS)
            replicates[int(match.group(1))] = table[table["time_step"].isin(time_points)].reset_index(drop=True)
            if len(replicates) == len(wanted):
                break
    missing = sorted(set(wanted) - set(replicates))
    if missing:
        raise FileNotFoundError(f"{path}: replicates {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return motif, replicates


def analyse(job):
    """Score the three gene pairs of replicate ``p`` of a motif."""
    motif, p, time_points, split = job
    cells = REPLICATES[motif][p].copy()                             # one time point: all twin pairs
    if len(time_points) == 2:
        cells = sample_cells_once(cells, time_points, split=tuple(split), seed=101010 + p)            # every cell measured once
    result = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + p, correction="none", variance=VARIANCE,
                                include_singletons=INCLUDE_SINGLETONS)
    result.insert(0, "replicate", p)
    result.insert(0, "motif", motif)
    return result


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs="+", default=[1, 20], help="two values = split design; one value (20) = all 12,000 clones at that time")
    ap.add_argument("--motifs", nargs="+", default=list(MOTIFS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-replicates", type=int, default=100, help="replicates per motif")
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--include-singletons", action="store_true", help="cross sisters also enter the statistics at t1 / t2 (package option include_singletons)")
    ap.add_argument("--simulation-dir", default=os.path.join(project, "final_figure_data", "identifying_motifs", "simulation_data"),
                    help="folder of the <motif>.tar.gz archives")
    a = ap.parse_args()
    VARIANCE = a.variance; INCLUDE_SINGLETONS = a.include_singletons
    if a.out is None:
        name = "twin_cross_correlation_z_scores_motifs.csv" if len(a.time_points) == 2 else "twin_z_scores_motifs_all_clones.csv"
        a.out = os.path.join(project, "final_figure_data", "identifying_motifs", "analysis_data", name)
    jobs = [(m, p, a.time_points, a.split) for m in a.motifs for p in range(a.n_replicates)]
    # read every needed replicate once, one process per archive
    load_jobs = [(a.simulation_dir, m, set(range(a.n_replicates)), tuple(a.time_points)) for m in a.motifs]
    with mp.Pool(min(a.jobs, len(load_jobs))) as pool:
        REPLICATES.update(pool.map(load_replicates, load_jobs, chunksize=1))
    print("read replicates: " + ", ".join(f"{m} {len(s)}" for m, s in REPLICATES.items()))
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse, jobs, chunksize=1)
    table = pd.concat(results, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")
