"""Same as twin_cross_correlation_z_scores_motifs.py, but with 12,000 clones per system: two replicates are merged (identifying_motifs).
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Figure   : identifying_motifs (fan-out, feed-forward loop, regulated mutual; genes 1, 2, 3), 12,000-clone version.
Design   : replicates 2p and 2p+1 of a motif (independent simulations, same parameters) are stacked into one system of 12,000 clones
           (clone ids of the second replicate + 6000), p = 0..49 for --reps 0-99 (feed-forward and mutual regulation only have 100 replicates, so 50 systems).
           Same pipeline as the 6,000-clone analysis: time points 1 h and 20 h, split 1 : 1 : 2 (now 3000 twin pairs at t1, 3000 at t2, 6000 cross pairs),
           seed 101010 + p, no multiple-testing correction. Scores only (no bootstrap).
Input    : [2026-11-29] default (--source merged): merged systems from simulation_data/merged_12k/<motif>.tar.gz (system p = replicates 2p, 2p + 1),
           the real 12,000-clone simulations from simulation_data/motifs_12k_clones. --source replicates stacks the 6,000-clone files of
           twin_cross_correlation_z_scores_motifs.py instead (same result).
Output   : analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv  (columns of twin_cross_correlation_z_scores_motifs.csv; rep = merged-system index p)
Note     : n_permutations=2, so the permutation-based p_delta / z_gamma columns are meaningless in this file (not used by any plot).
All clones: --time-points 20 scores all 12,000 twin pairs at t2 (no cross group, no z_dagger) -> analysis_data/twin_z_scores_motifs_all_clones_12k.csv.
[2026-11-17] 100 systems per motif (--n-systems 100, the default): feed-forward and mutual regulation = 50 merged 6k pairs (rep 0-49, the rows of
           the earlier 50-system file) + the 50 real 12,000-clone simulations of simulation_data/motifs_12k_clones (rep 50-99); fan-out = 100 merged
           6k pairs (replicates 0-199). Columns source (merged_6k / simulated_12k) and source_reps tell which. --reps is no longer used.
[2026-12-03] REMOVED (sandwich variance): the columns var_r_xy, var_r_yx, var_rho_s, z_sw_xy, z_sw_yx are no longer written; the direction test is the
           package's z_dir_xy / z_dir_yx (exact variance; z_sw was a copy of it since 2026-11-18). The split check stays (check_split). The former text:
[2026-11-17] Sandwich direction z (two time points only), the direction test of causal_direction_inference (directed_score_z_scores.py, z_sw): on the clone split of the package
           z_sw_xy = (|rho_dag_xy| - |rho_s_tb|) / sqrt(Var(rho_dag_xy) + Var(rho_s_tb)), z_sw_yx the same with rho_dag_yx; both variances are sandwich variances from the system's own units (cross pairs, twin pairs at t_b).
           Extra columns var_r_xy, var_r_yx, var_rho_s, z_sw_xy, z_sw_yx. The recomputed rho_dag and C are checked against the package's values.
Usage    : python twin_cross_correlation_z_scores_motifs_12k.py [--n-systems 100] [--jobs 16] [--time-points 1 20 | 20]
"""
import argparse
import multiprocessing as mp
import io
import os
import re
import sys
import tarfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "causal_direction_inference", "analysis_code"))   # [2026-11-17] shared sandwich functions
from twin_cross_correlation_z_scores_motifs import MOTIFS, find_file, COLUMNS, GENES, N_CLONES
# from directed_score_z_scores import corr_and_variance, shared_C, twin_C_variance      [2026-12-03 replaced: sandwich removed]
from directed_score_z_scores import corr, shared_C
# from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer   # [2026-11-17 replaced: + _split_clones]
from twinfer.inference.covariance_decomposition_z_scores import _split_clones, infer_with_twinfer
# VARIANCE = "sandwich"               # [2026-11-18] --variance; set in main(), inherited by the workers   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
VARIANCE = "exact"                  # [2026-11-22] --variance; set in main(), inherited by the workers
INCLUDE_SINGLETONS = False          # [2026-11-22] --include-singletons (as before 2026-11-22: cross sisters in the t_b statistics)


# def package_direction_test(result):      [2026-12-03 removed: z_sw = copy of z_dir, the package column is used directly]
    # """[2026-11-18] Sandwich: z_sw_xy / z_sw_yx = the package's z_dir (same estimates and sandwich SDs as every figure)."""
    # if VARIANCE in ("sandwich", "exact"):            # [2026-11-22] + exact
        # result["z_sw_xy"], result["z_sw_yx"] = result["z_dir_xy"], result["z_dir_yx"]
    # return result


# def add_sandwich_z(result, table, seed, time_points, split):      [2026-12-03 replaced: sandwich removed; only the split check is kept]
#     """[2026-11-17] Adds var_r_xy, var_r_yx, var_rho_s, z_sw_xy, z_sw_yx to the rows of infer_with_twinfer (two time points; same clone split as the package, as in causal_direction_inference)."""
def check_split(result, table, seed, time_points, split):
    """[2026-12-03] Recomputes rho_s at t_b and rho_dag in both directions on the package's clone split and asserts they equal the package values
    (the check of the former add_sandwich_z, without its sandwich columns). Returns result unchanged."""
    if len(time_points) != 2:
        return result
    t_a, t_b = sorted(time_points)
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(seed)
    _, twins_b, cross = _split_clones(both, tuple(split), rng)
    sister_a = rng.randint(1, 3, len(cross))
    a = rows_a.reindex(list(zip(cross, sister_a)))[GENES].to_numpy(float)
    b = rows_b.reindex(list(zip(cross, 3 - sister_a)))[GENES].to_numpy(float)
    tw = rows_b.reindex(list(zip(np.repeat(twins_b, 2), np.tile([1, 2], len(twins_b)))))[GENES].to_numpy(float).reshape(len(twins_b), 2, len(GENES))
    out = []
    for row in result.itertuples():
        i, j = GENES.index(row.gene_x), GENES.index(row.gene_y)
        # C, var_C = shared_C(tw[:, :, [i, j]], b[:, [i, j]]), twin_C_variance(tw[:, :, [i, j]], b[:, [i, j]])   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
        bt = b[:, [i, j]] if INCLUDE_SINGLETONS else b[:0, [i, j]]      # [2026-11-22] cross sisters in the t_b cells only with --include-singletons
        # C, var_C = shared_C(tw[:, :, [i, j]], bt), twin_C_variance(tw[:, :, [i, j]], bt)      [2026-12-03 replaced: sandwich removed]
        # r_xy, var_xy = corr_and_variance(a[:, i], b[:, j])
        # r_yx, var_yx = corr_and_variance(a[:, j], b[:, i])
        C = shared_C(tw[:, :, [i, j]], bt)
        r_xy, r_yx = corr(a[:, i], b[:, j]), corr(a[:, j], b[:, i])
        # assert max(abs(C - row.C_tb), abs(r_xy - row.rho_dag_xy), abs(r_yx - row.rho_dag_yx)) < 1e-9, f"split differs from the package: {row.gene_x} {row.gene_y}"   # [2026-11-18 renamed: C -> rho_s]
        assert max(abs(C - row.rho_s_tb), abs(r_xy - row.rho_dag_xy), abs(r_yx - row.rho_dag_yx)) < 1e-9, f"split differs from the package: {row.gene_x} {row.gene_y}"
        # out.append(dict(var_r_xy=var_xy, var_r_yx=var_yx, var_C_sw=var_C, z_sw_xy=(abs(r_xy) - abs(C)) / np.sqrt(var_xy + var_C), z_sw_yx=(abs(r_yx) - abs(C)) / np.sqrt(var_yx + var_C)))   # [2026-11-18 renamed: C -> rho_s]
        # out.append(dict(var_r_xy=var_xy, var_r_yx=var_yx, var_rho_s=var_C, z_sw_xy=(abs(r_xy) - abs(C)) / np.sqrt(var_xy + var_C), z_sw_yx=(abs(r_yx) - abs(C)) / np.sqrt(var_yx + var_C)))
    # return pd.concat([result.reset_index(drop=True), pd.DataFrame(out)], axis=1)      [2026-12-03 replaced: no sandwich columns]
    return result


# [2026-11-29] The merged systems are read from final_figure_data/identifying_motifs/simulation_data/merged_12k/<motif>.tar.gz
# (paper_analysis/merge_simulations_12k.py; member system_<p>.csv = replicate 2p, then 2p + 1 with clone ids + 6000; checked identical to the
# sources, verify_<motif>.csv). --source replicates stacks the 6,000-clone files here instead (the earlier input).
SOURCE = "merged"
MERGED_DIR = "final_figure_data/identifying_motifs/simulation_data/merged_12k"
SYSTEMS = {}                        # {motif: {p: table}}, filled in main() before the workers start (inherited by fork)


def load_merged_systems(job):
    """(project, motif, wanted systems p, time points[, required systems]) -> (motif, {p: table at the time points}); one sequential pass.
    [2026-11-29] Systems not in `required` may be missing (shipped data: feed-forward / mutual systems 50-99 are separate 12k files)."""
    # project, motif, wanted, time_points = job   # [2026-11-29 replaced: + required systems]
    project, motif, wanted, time_points, required = job if len(job) == 5 else (*job, None)
    required = set(wanted) if required is None else set(required)
    # path = os.path.join(project, MERGED_DIR, f"{motif}.tar.gz")   # [2026-11-29 replaced: --merged-dir (absolute or relative to the project)]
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
    # missing = sorted(set(wanted) - set(systems))   # [2026-11-29 replaced: only the required systems must be in the archive]
    missing = sorted(required - set(systems))
    if missing:
        raise FileNotFoundError(f"{path}: systems {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return motif, systems


def analyse_merged(job):
    project, motif, p, time_points, split = job
    if SOURCE == "merged":                                       # [2026-11-29] the stored system p
        table = SYSTEMS[motif][p].copy()
    else:
        parts = []
        for k, rep in enumerate((2 * p, 2 * p + 1)):
            t = pd.read_csv(find_file(project, motif, rep), usecols=COLUMNS)
            t = t[t["time_step"].isin(time_points)].copy()
            t["clone_id"] = t["clone_id"] + N_CLONES * k
            parts.append(t)
        table = pd.concat(parts, ignore_index=True)
    # result = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + p, correction="none", n_permutations=2)   # [2026-11-18 replaced: variance option]
    # result = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + p, correction="none", n_permutations=2, variance=VARIANCE)   # [2026-11-22 replaced: + include_singletons]
    result = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + p, correction="none", n_permutations=2, variance=VARIANCE,
                                include_singletons=INCLUDE_SINGLETONS)
    # result = add_sandwich_z(result, table, 101010 + p, time_points, split)      # [2026-11-17]      [2026-12-03 replaced: check_split, no sandwich columns]
    # result = package_direction_test(result)                                 # [2026-11-18]
    result = check_split(result, table, 101010 + p, time_points, split)
    result.insert(0, "rep", p)
    result.insert(0, "motif", motif)
    result["source"], result["source_reps"] = "merged_6k", f"{2 * p},{2 * p + 1}"      # [2026-11-17]
    return result


# [2026-11-17] 100 systems per motif. Real 12,000-clone simulations (simulation_data/motifs_12k_clones, 50 replicates each of feed-forward and
# mutual regulation, made 2026-11-11 with the corrected model) are used where they exist, and the rest are merged 6000-clone replicate pairs:
#   feed_forward, mutual_regulation: rep 0-49 = merged 6k pairs (2p, 2p+1) of the 100 corrected 6k replicates (same rows as before 2026-11-17),
#                                    rep 50-99 = simulated 12k replicates 0-49 (seed 101010 + rep)
#   fan_out (no 12k simulation; its 6k simulations were never affected by the model correction): rep 0-99 = merged 6k pairs of replicates 0-199
# SIMULATED_12K_DIR = "simulation_data/motifs_12k_clones"   # [2026-11-17 replaced: moved to the figure folder; the old path is a link]
SIMULATED_12K_DIR = "final_figure_data/identifying_motifs/simulation_data/motifs_12k_clones"
N_CLONES_12K = 12000


def find_file_12k(project, motif, rep):
    """Newest 12,000-clone simulation file of this motif and replicate (some feed-forward replicates were run twice; both runs are complete)."""
    kind = MOTIFS[motif][1]
    folder = os.path.join(project, SIMULATED_12K_DIR)
    pattern = re.compile(rf"^df_rows_.*_ncells_{N_CLONES_12K}_{kind}_{rep}_[0-9a-f]{{8}}\.csv$")
    files = [f for f in os.listdir(folder) if pattern.match(f)]
    if not files:
        raise FileNotFoundError(f"{motif} 12k replicate {rep} in {folder}")
    return os.path.join(folder, max(files, key=lambda f: os.path.getmtime(os.path.join(folder, f))))


def analyse_simulated_12k(job):
    project, motif, rep_index, sim_rep, time_points, split = job
    if SOURCE == "merged" and rep_index in SYSTEMS.get(motif, {}):     # [2026-11-29] archive written by simulation_code/ (loaded only then)
        table = SYSTEMS[motif][rep_index].copy()
    else:                                                               # shipped data: a separate 12,000-clone file (motifs_12k_clones)
        table = pd.read_csv(find_file_12k(project, motif, sim_rep), usecols=COLUMNS)
        table = table[table["time_step"].isin(time_points)]
    assert table["clone_id"].nunique() == N_CLONES_12K, f"{motif} 12k replicate {sim_rep}: not {N_CLONES_12K} clones"
    # result = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + rep_index, correction="none", n_permutations=2)   # [2026-11-18 replaced: variance option]
    # result = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + rep_index, correction="none", n_permutations=2, variance=VARIANCE)   # [2026-11-22 replaced: + include_singletons]
    result = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + rep_index, correction="none", n_permutations=2, variance=VARIANCE,
                                include_singletons=INCLUDE_SINGLETONS)
    # result = add_sandwich_z(result, table, 101010 + rep_index, time_points, split)      # [2026-11-17]      [2026-12-03 replaced: check_split, no sandwich columns]
    # result = package_direction_test(result)                                 # [2026-11-18]
    result = check_split(result, table, 101010 + rep_index, time_points, split)
    result.insert(0, "rep", rep_index)
    result.insert(0, "motif", motif)
    result["source"], result["source_reps"] = "simulated_12k", str(sim_rep)
    return result


def analyse(job):
    return analyse_simulated_12k(job[1:]) if job[0] == "simulated_12k" else analyse_merged(job[1:])


def system_jobs(project, motif, n_systems, time_points, split):
    """(kind, ...) jobs for systems 0..n_systems-1 of one motif: merged 6k pairs first, then the simulated 12k replicates."""
    n_simulated = 0 if motif == "fan_out" else n_systems // 2
    n_merged = n_systems - n_simulated
    jobs = [("merged_6k", project, motif, p, time_points, split) for p in range(n_merged)]
    jobs += [("simulated_12k", project, motif, n_merged + k, k, time_points, split) for k in range(n_simulated)]
    return jobs


if __name__ == "__main__":
    project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99", help="source replicate range; merged systems are p = 0..(n/2 - 1)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs="+", default=[1, 20], help="two values = split design; one value (20) = all 12,000 clones at that time")
    ap.add_argument("--motifs", nargs="+", default=list(MOTIFS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-systems", type=int, default=100, help="12,000-clone systems per motif ([2026-11-17], see system_jobs)")
    # ap.add_argument("--variance", default="sandwich", choices=["sandwich", "package"], help="[2026-11-18] standard deviations of the z-scores (twinfer variance option)")   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # ap.add_argument("--variance", default="exact", choices=["exact", "sandwich", "package"], help=...)      [2026-12-03 replaced: sandwich removed]
    ap.add_argument("--variance", default="exact", choices=["exact", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--include-singletons", action="store_true", help="[2026-11-22] cross sisters also enter the statistics at t_a / t_b (package include_singletons; before 2026-11-22 always)")
    ap.add_argument("--source", default="merged", choices=["merged", "replicates"],
                    help="[2026-11-29] merged = the stored 12,000-clone systems of simulation_data/merged_12k (default); replicates = stack the 6,000-clone files here")
    ap.add_argument("--merged-dir", default=MERGED_DIR,
                    help="[2026-11-29] folder of the <motif>.tar.gz archives (absolute, or relative to the project); default the stored data")
    a = ap.parse_args()
    VARIANCE = a.variance; INCLUDE_SINGLETONS = a.include_singletons
    SOURCE = a.source
    MERGED_DIR = a.merged_dir
    if a.out is None:
        name = "twin_cross_correlation_z_scores_motifs_12k.csv" if len(a.time_points) == 2 else "twin_z_scores_motifs_all_clones_12k.csv"
        a.out = os.path.join(project, "final_figure_data", "identifying_motifs", "analysis_data", name)
    # [2026-11-17 replaced: 100 systems per motif (real 12k simulations + merged 6k pairs), see system_jobs; --reps is no longer used]
    # lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    # n_systems = (int(hi) - int(lo) + 1) // 2
    # jobs = [(project, m, p, a.time_points, a.split) for p in range(int(lo) // 2, int(lo) // 2 + n_systems) for m in a.motifs]
    # with mp.Pool(a.jobs) as pool:
    #     results = pool.map(analyse_merged, jobs, chunksize=1)
    jobs = [j for m in a.motifs for j in system_jobs(project, m, a.n_systems, a.time_points, a.split)]
    if SOURCE == "merged":          # [2026-11-29] read every needed merged system once, one process per archive
        # wanted = {m: {j[3] for j in jobs if j[0] == "merged_6k" and j[2] == m} for m in a.motifs}   # [2026-11-29 replaced: all systems,
        # load_jobs = [(project, m, wanted[m], tuple(a.time_points)) for m in a.motifs if wanted[m]]  #  the merged ones required]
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
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")
