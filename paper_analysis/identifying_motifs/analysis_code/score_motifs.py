"""z-scores and cross-time correlations of the three gene pairs of each motif: 100 systems of 12,000 clones per motif.

Makes  : one row per motif x system x gene pair with z_rho, z_rho_s, z_rho_Delta at t1 and t2, the cross-time correlations and z-scores (rho_dag_xy, ...)
         and the direction score z_rho_dag_minus_rho_s_xy / _yx (|rho_dag| - |rho_s| divided by its jackknife standard error)
Input  : simulation_data/merged_12k/<motif>.tar.gz; in the stored data, systems 50-99 of feed_forward and mutual_regulation are separate
         files in simulation_data/motifs_12k_clones/
Output : analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv; columns source and source_reps tell where a system comes from
Design : the clones of a system are split at random 1 : 1 : 2 into 3,000 twin pairs at t1 = 1 h, 3,000 twin pairs at t2 = 20 h and 6,000 cross pairs
         (one sister at t1, the other at t2); seed 101010 + system; no multiple-testing correction.
         p_delta is not meaningful in this table (only 2 permutations are run).
Run    : python score_motifs.py [--n-systems 100] [--jobs 8] [--merged-dir DIR] [--out CSV]
         --time-points 20 scores all 12,000 twin pairs at t2 instead (no cross pairs) -> analysis_data/twin_z_scores_motifs_all_clones_12k.csv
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
from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once
# %% Settings
VARIANCE = "exact"  # --variance; set in main(), inherited by the workers
INCLUDE_SINGLETONS = False  # --include-singletons: cross sisters also enter the statistics at t1 / t2
MERGED_DIR = "final_figure_data/identifying_motifs/simulation_data/merged_12k"
SYSTEMS = {}                        # {motif: {p: table}}, filled in main() before the workers start (inherited by fork)


# %% Functions
def load_merged_systems(job):
    """(project, motif, wanted systems p, time points[, required systems]) -> (motif, {p: table at the time points}); one sequential pass.
    Systems not in `required` may be missing (stored data: feed-forward / mutual systems 50-99 are separate 12k files)."""
    project, motif, wanted, time_points, required = job if len(job) == 5 else (*job, None)
    required = set(wanted) if required is None else set(required)
    path = os.path.join(project, MERGED_DIR, f"{motif}.tar.gz") if not os.path.isabs(MERGED_DIR) else os.path.join(MERGED_DIR, f"{motif}.tar.gz")
    systems = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members in order, nothing extracted to disk
        for member in tar:
            match = re.search(r"system_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it into memory first
            table = pd.read_csv(raw, usecols=COLUMNS)
            systems[int(match.group(1))] = table[table["time_step"].isin(time_points)].reset_index(drop=True)
            if len(systems) == len(wanted):
                break
    missing = sorted(required - set(systems))
    if missing:
        raise FileNotFoundError(f"{path}: systems {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return motif, systems


def analyse_merged(job):
    """Score system ``p`` of a motif read from the archive; the result is labelled merged_6k."""
    project, motif, p, time_points, split = job
    table = SYSTEMS[motif][p].copy()
    cells = sample_cells_once(table, time_points, split=tuple(split), seed=101010 + p)            # every cell measured once
    result = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + p, correction="none", n_permutations=2, variance=VARIANCE,
                                include_singletons=INCLUDE_SINGLETONS)
    result.insert(0, "rep", p)
    result.insert(0, "motif", motif)
    result["source"], result["source_reps"] = "merged_6k", f"{2 * p},{2 * p + 1}"
    return result


# The 100 systems of a motif in the stored data:
#   feed_forward, mutual_regulation: systems 0-49 = two 6,000-clone simulations each, systems 50-99 = 12,000-clone simulations (SIMULATED_12K_DIR)
#   fan_out: systems 0-99 = two 6,000-clone simulations each
SIMULATED_12K_DIR = "final_figure_data/identifying_motifs/simulation_data/motifs_12k_clones"
N_CLONES_12K = 12000


def find_file_12k(project, motif, rep):
    """Newest 12,000-clone simulation file of this motif and replicate (a replicate can have more than one)."""
    kind = MOTIFS[motif]
    folder = os.path.join(project, SIMULATED_12K_DIR)
    pattern = re.compile(rf"^df_rows_.*_ncells_{N_CLONES_12K}_{kind}_{rep}_[0-9a-f]{{8}}\.csv$")
    files = [f for f in os.listdir(folder) if pattern.match(f)]
    if not files:
        raise FileNotFoundError(f"{motif} 12k replicate {rep} in {folder}")
    return os.path.join(folder, max(files, key=lambda f: os.path.getmtime(os.path.join(folder, f))))


def analyse_simulated_12k(job):
    """Score one separate 12,000-clone simulation of a motif (system ``rep_index``, file ``sim_rep``), and label it simulated_12k."""
    project, motif, rep_index, sim_rep, time_points, split = job
    if rep_index in SYSTEMS.get(motif, {}):  # archive written by simulation_code/ (loaded only then)
        table = SYSTEMS[motif][rep_index].copy()
    else:                                                               # stored data: a separate 12,000-clone file (motifs_12k_clones)
        table = pd.read_csv(find_file_12k(project, motif, sim_rep), usecols=COLUMNS)
        table = table[table["time_step"].isin(time_points)]
    assert table["clone_id"].nunique() == N_CLONES_12K, f"{motif} 12k replicate {sim_rep}: not {N_CLONES_12K} clones"
    cells = sample_cells_once(table, time_points, split=tuple(split), seed=101010 + rep_index)    # every cell measured once
    result = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + rep_index, correction="none", n_permutations=2, variance=VARIANCE,
                                include_singletons=INCLUDE_SINGLETONS)
    result.insert(0, "rep", rep_index)
    result.insert(0, "motif", motif)
    result["source"], result["source_reps"] = "simulated_12k", str(sim_rep)
    return result


def analyse(job):
    """Run one job: a 12,000-clone simulation file (``simulated_12k``) or a system of the archive."""
    return analyse_simulated_12k(job[1:]) if job[0] == "simulated_12k" else analyse_merged(job[1:])


def system_jobs(project, motif, n_systems, time_points, split):
    """(kind, ...) jobs for systems 0..n_systems-1 of one motif: merged 6k pairs first, then the simulated 12k replicates."""
    n_simulated = 0 if motif == "fan_out" else n_systems // 2
    n_merged = n_systems - n_simulated
    jobs = [("merged_6k", project, motif, p, time_points, split) for p in range(n_merged)]
    jobs += [("simulated_12k", project, motif, n_merged + k, k, time_points, split) for k in range(n_simulated)]
    return jobs


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs="+", default=[1, 20], help="two values = split design; one value (20) = all 12,000 clones at that time")
    ap.add_argument("--motifs", nargs="+", default=list(MOTIFS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-systems", type=int, default=100, help="12,000-clone systems per motif (see system_jobs)")
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--include-singletons", action="store_true", help="cross sisters also enter the statistics at t_a / t_b (package option include_singletons)")
    ap.add_argument("--merged-dir", default=MERGED_DIR,
                    help="folder of the <motif>.tar.gz archives (absolute, or relative to the project); default the stored data")
    a = ap.parse_args()
    VARIANCE = a.variance; INCLUDE_SINGLETONS = a.include_singletons
    MERGED_DIR = a.merged_dir
    if a.out is None:
        name = "twin_cross_correlation_z_scores_motifs_12k.csv" if len(a.time_points) == 2 else "twin_z_scores_motifs_all_clones_12k.csv"
        a.out = os.path.join(project, "final_figure_data", "identifying_motifs", "analysis_data", name)
    jobs = [j for m in a.motifs for j in system_jobs(project, m, a.n_systems, a.time_points, a.split)]
    # read every needed system once, one process per archive
    # An archive written by identifying_motifs/simulation_code/ holds all 100 systems of a motif (its manifest has one source_file per
    # system); the stored merged archives hold the merged 6k pairs only (manifest columns source_file_a / source_file_b). For the first,
    # every job reads its system from the archive; for the second, only the merged jobs do (systems 50-99 are separate 12k files).
    folder = MERGED_DIR if os.path.isabs(MERGED_DIR) else os.path.join(project, MERGED_DIR)
    direct = {m: "source_file" in pd.read_csv(os.path.join(folder, f"manifest_{m}.csv"), nrows=1).columns for m in a.motifs}
    wanted = {m: {j[3] for j in jobs if j[2] == m and (direct[m] or j[0] == "merged_6k")} for m in a.motifs}
    load_jobs = [(project, m, wanted[m], tuple(a.time_points), wanted[m]) for m in a.motifs if wanted[m]]
    with mp.Pool(min(a.jobs, len(load_jobs))) as pool:
        SYSTEMS.update(pool.map(load_merged_systems, load_jobs, chunksize=1))
    print("read merged systems: " + ", ".join(f"{m} {len(s)}" for m, s in SYSTEMS.items()))
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse, jobs, chunksize=1)
    table = pd.concat(results, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")
