"""Twin covariance decomposition z-scores for the parameter scan (single-state simulations and two-state systems).
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Figure   : parameter_scan (used by heterogeneity_vs_regulation and causal_direction_inference).
Used for : the ROC panels (analysis_code/roc_of_z_scores.py -> plot_code/plot_roc_panels.py) and the AUPRC plots (auprc_of_z_scores.py -> plot_auprc.py).

Input    : minimal simulation files, one per parameter set (final_figure_data/parameter_scan/simulation_data):
             parameter_scan_complete/<topology>/df_row_*.csv.gz   single-state simulations, one file per parameter set
             parameter_scan_minimal/<topology>/<file>             files named in the two-state pair lists
           input_folder/two_state_pairs_<topology>.csv           columns file1, file2: pairs of simulations (25,000 per topology)
                                                                  whose protein levels differ (Brunner-Munzel p < 0.01 for both genes)
           Topologies: A_B (no regulation), A_to_B (gene_1 -> gene_2), A_and_B (gene_1 <-> gene_2), A_rep_B (gene_1 -| gene_2).
           Each file has 6,000 twin pairs (clone_id; replicate 1, 2 = the two sisters) at time steps 1 and 20;
           only time_step == 20 and the columns gene_1_mRNA, gene_2_mRNA are used.
Systems  : single_state  the 6,000 twin pairs of one simulation
           two_state     3,000 twin pairs (the lower half of the sorted clone ids) from file1 + 3,000 twin pairs (the upper half) from file2
Output   : analysis_data/twin_covariance_decomposition_z_scores.csv, one row per system with columns
             topology, system, set_id (single_state) or file1/file2 (two_state), N (twin pairs, 6,000),
             z_rho, z_rho_s, z_rho_Delta, h_x, h_y, S, rho_s, U, sigma_rho, A_s, A_u, c, r_delta
           The statistics are computed by twinfer.inference.covariance_decomposition_z_scores (defined there; N = number of twin pairs).
           A system in which a gene has no variance gets empty statistics.
[2026-11-17] --n-twins 3000 --direction (the 12k-total-like design on the same clones; defaults = the behaviour above):
           twin z-scores from N_TWINS twin pairs at t2 (the first N of a fixed random order of the clones, seed 101010; two-state: of the merged
           6,000), and the cross-time z-scores of ALL clones of the system (the same clones are reused): per clone one sister (random, seed 202020)
           at t1 = 1 h and the other at t2 = 20 h; rho_dag_xy = Spearman(gene_1 at t1, gene_2 at t2), rho_dag_yx = Spearman(gene_2 at t1, gene_1 at t2),
           z_dag = rho_dag * sqrt(N_cross - 1) (no difference score). Extra columns N_cross, rho_dag_xy, rho_dag_yx, z_dag_xy, z_dag_yx;
           default output analysis_data/twin_covariance_decomposition_z_scores_3000_twins_direction.csv.
[2026-11-18; removed 2026-12-03] --variance sandwich (default until 2026-11-22): z_rho, z_rho_s, z_rho_Delta use the sandwich variances of the twinfer package, z_dag = rho_dag / sandwich SD,
           and with --direction the direction test z_dir_xy, z_dir_yx = (|rho_dag| - |rho_s|) / sqrt(sigma_dag^2 + sigma_rho_s^2) is added; columns sigma_rho_s,
           sigma_D, sigma_dag_xy/yx, low_expression (a gene expressed in < 5% of the cells). --variance package gives the earlier formulas.
Random pairs (control): with --break-twins the twin structure is destroyed before the statistics are computed: the second sister of each
           clone is replaced by the second sister of another clone (a random permutation of the clones without fixed points, seed 12345, the same
           permutation for both genes). The output defaults to analysis_data/twin_covariance_decomposition_z_scores_random_pairs.csv.
           [2026-11-17] With --direction the cross-time pairs are broken too: the t2 cell of clone i is the t2 sister of clone permutation[i]
           (the same permutation), so rho_dag compares unrelated cells.
Usage    : python twin_covariance_decomposition_z_scores.py [--topologies A_B A_to_B ...] [--jobs 8] [--limit 50] [--break-twins]
                  [--simulation-dir DIR] [--pairs-dir DIR] [--out CSV]
           --limit n only processes the first n single-state files and n pairs of each topology (for testing).
Requires : numpy, pandas (the twinfer-code environment).
Runtime  : about 0.15 s per file; all 4 topologies (200,000 systems) take about 8 CPU hours, i.e. minutes on a cluster node with many processes.
"""
import argparse
import multiprocessing as mp
import os
import re

import numpy as np
import pandas as pd

# from twinfer.inference.covariance_decomposition_z_scores import sister_arrays, twin_stats_or_nan      # the statistics (shared by all figures)   # [2026-11-17 replaced: + average_rank]
# from twinfer.inference.covariance_decomposition_z_scores import average_rank, sister_arrays, twin_stats_or_nan   # [2026-11-18 replaced: + sandwich SD of rho_dag]
# from twinfer.inference.covariance_decomposition_z_scores import _sandwich_sd_of_correlation, average_rank, sister_arrays, twin_stats_or_nan      # the statistics (shared by all figures)   # [2026-11-19 replaced: package SD for low-expressed genes]
# from twinfer.inference.covariance_decomposition_z_scores import _low_expressed, _sandwich_sd_of_correlation, average_rank, sister_arrays, twin_stats_or_nan      # the statistics (shared by all figures)   # [2026-11-22 replaced: + z_dir, jackknife covariance]
# from twinfer.inference.covariance_decomposition_z_scores import (_low_expressed, _sandwich_sd_of_correlation, average_rank, sister_arrays, twin_stats_or_nan,
#                                                                  jackknife_covariance_rho_dag_rho_s, z_dir)      # [2026-12-03 replaced: sandwich removed from the package]
from twinfer.inference.covariance_decomposition_z_scores import (average_rank, sister_arrays, twin_stats_or_nan,
                                                                 jackknife_covariance_rho_dag_rho_s, z_dir)      # the statistics (shared by all figures)

TOPOLOGIES = ["A_B", "A_to_B", "A_and_B", "A_rep_B"]
TIME_STEP = 20
BREAK_TWINS = False                 # set from --break-twins in main(); inherited by the worker processes
SEED_BREAK = 12345
# [2026-11-17] twin subset and cross-time direction (set from --n-twins / --direction in main(); inherited by the worker processes)
N_TWINS = None                      # twin pairs at t2 used for z_rho, z_rho_s, z_rho_Delta (None = all clones)
DIRECTION = False                   # also z_dag_xy, z_dag_yx from ALL clones (one sister at T1, the other at TIME_STEP)
T1 = 1
SEED_TWINS, SEED_DIRECTION = 101010, 202020
# VARIANCE = "sandwich"               # [2026-11-18] variance of the z-scores (--variance; "package" = the earlier formulas); set in main(), inherited by the workers   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
VARIANCE = "exact"                  # [2026-11-22] variance of the z-scores (--variance: exact / package; [2026-12-03] sandwich removed); set in main(), inherited by the workers
GENES = ["gene_1_mRNA", "gene_2_mRNA"]


# ---------------------------------------------------------------- reading the simulations
def read_sisters(path):
    """-> (clone ids, {gene: (n_twins, 2) array}) at TIME_STEP, rows ordered by clone_id, columns = sister 1, 2.
    [2026-11-17] With DIRECTION also the t1 arrays: {gene: (n_twins, 2)} at T1 in the same clone order, under the key (gene, "t1")."""
    table = pd.read_csv(path, usecols=["clone_id", "replicate", "time_step"] + GENES)
    # return sister_arrays(table, GENES, TIME_STEP)   # [2026-11-17 replaced: + the t1 arrays for the cross-time correlation]
    clones, data = sister_arrays(table, GENES, TIME_STEP)
    if DIRECTION:
        clones1, data1 = sister_arrays(table, GENES, T1)
        assert np.array_equal(clones, clones1), f"clones differ between time steps {T1} and {TIME_STEP} in {path}"
        data.update({(g, "t1"): data1[g] for g in GENES})
    return clones, data


def direction_stats(data):
    """[2026-11-17] Cross-time correlations of ALL clones of the system: one sister (chosen at random, seed SEED_DIRECTION) measured at t1 and the
    other at t2. rho_dag_xy = Spearman(X at t1, Y at t2), rho_dag_yx = Spearman(Y at t1, X at t2), z_dag = rho_dag * sqrt(N_cross - 1)."""
    x1, y1, x2, y2 = data[(GENES[0], "t1")], data[(GENES[1], "t1")], data[GENES[0]], data[GENES[1]]
    n = len(x1)
    first = np.random.RandomState(SEED_DIRECTION).randint(0, 2, n)            # sister measured at t1 (0 or 1); the other one at t2
    rows = np.arange(n)
    a = {"x": x1[rows, first], "y": y1[rows, first]}
    # b = {"x": x2[rows, 1 - first], "y": y2[rows, 1 - first]}   # [2026-11-17 replaced: with --break-twins the t2 cell comes from another clone]
    partner = derangement(n, SEED_BREAK) if BREAK_TWINS else rows               # random pairs: the t2 sister of another clone (same permutation for both genes)
    b = {"x": x2[partner, 1 - first[partner]], "y": y2[partner, 1 - first[partner]]}
    out = {"N_cross": n}
    for d, (u, v) in {"xy": (a["x"], b["y"]), "yx": (a["y"], b["x"])}.items():
        r = np.corrcoef(average_rank(u), average_rank(v))[0, 1] if np.std(u) > 0 and np.std(v) > 0 else np.nan
        # out[f"rho_dag_{d}"], out[f"z_dag_{d}"] = r, r * np.sqrt(n - 1)   # [2026-11-18 replaced: --variance sandwich -> z_dag = rho_dag / sandwich SD]
        # if VARIANCE == "sandwich":      [2026-12-03 removed: sandwich variance]
            # ru, rv = average_rank(u), average_rank(v)
            # sd = _sandwich_sd_of_correlation(ru - ru.mean(), rv - rv.mean()) if np.isfinite(r) else np.nan
            # if np.isfinite(r) and _low_expressed(a["x"], a["y"], b["x"], b["y"]):   # [2026-11-19] gene in < 5% of the cross cells: package SD
                # sd = 1 / np.sqrt(n - 1)
            # out[f"rho_dag_{d}"], out[f"sigma_dag_{d}"], out[f"z_dag_{d}"] = r, sd, r / sd
        # elif VARIANCE == "exact":      [2026-12-03 replaced: the sandwich branch above is gone]
        if VARIANCE == "exact":                                     # [2026-11-22] exact re-pairing SD (standardised ranks): 1 / sqrt(n - 1)
            out[f"rho_dag_{d}"], out[f"sigma_dag_{d}"], out[f"z_dag_{d}"] = r, 1 / np.sqrt(n - 1), r * np.sqrt(n - 1)
            out[f"cov_dir_{d}"] = direction_covariance(data, u, v) if (np.isfinite(r) and not BREAK_TWINS) else 0.0
        else:
            out[f"rho_dag_{d}"], out[f"z_dag_{d}"] = r, r * np.sqrt(n - 1)
    return out


def direction_covariance(data, u, v):
    """[2026-11-22] Delete-one-clone jackknife covariance of rho_dag (cross units: every clone, u at t1 and v at t2) and rho_s (the twin pairs
    at t2 of twin_subset, a subset of the same clones), for z_dir (twinfer.inference.covariance_decomposition_z_scores.jackknife_covariance_rho_dag_rho_s).
    The twin clones are also cross clones here, so the two estimates covary. With --break-twins it is not computed (0): the random-pair
    control mixes cells of different clones in both terms, so there is no clone to delete (documented approximation of that control only)."""
    n = len(u); keep = twin_keep(n)
    ru, rv = average_rank(u) - average_rank(u).mean(), average_rank(v) - average_rank(v).mean()
    xt, yt = data[GENES[0]][keep], data[GENES[1]][keep]
    rx = average_rank(xt.ravel()).reshape(xt.shape); rx = rx - rx.mean()
    ry = average_rank(yt.ravel()).reshape(yt.shape); ry = ry - ry.mean()
    cxy = 0.5 * (rx[:, 0] * ry[:, 1] + rx[:, 1] * ry[:, 0]); mx = 0.5 * (rx ** 2).sum(1); my = 0.5 * (ry ** 2).sum(1)
    return jackknife_covariance_rho_dag_rho_s(np.arange(n), (ru * rv, ru ** 2, rv ** 2), keep, (cxy, mx, my))


def twin_keep(n):
    """[2026-11-22] Clone indices used by twin_subset (same rule, so the covariance uses exactly the twin pairs of the twin statistics)."""
    if N_TWINS is None or N_TWINS >= n:
        return np.arange(n)
    return np.sort(np.random.RandomState(SEED_TWINS).permutation(n)[:N_TWINS])


def twin_subset(data):
    """[2026-11-17] The first N_TWINS clones of a fixed random order (seed SEED_TWINS) for the twin statistics at t2; all clones when N_TWINS is None."""
    n = len(data[GENES[0]])
    if N_TWINS is None or N_TWINS >= n:
        return {g: data[g] for g in GENES}
    keep = np.sort(np.random.RandomState(SEED_TWINS).permutation(n)[:N_TWINS])
    return {g: data[g][keep] for g in GENES}


def derangement(n, seed):
    """Random permutation of range(n) without fixed points."""
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(n)
    while (permutation == np.arange(n)).any():
        permutation = rng.permutation(n)
    return permutation


def stats_of(data):
    """z-scores of the two genes of one system ({gene: (N, 2) sister arrays}); with BREAK_TWINS the twin pairing is destroyed first."""
    x, y = data[GENES[0]], data[GENES[1]]
    if BREAK_TWINS:                                             # random pairs: sister 2 comes from another clone (same for both genes)
        permutation = derangement(len(x), SEED_BREAK)
        x, y = np.column_stack([x[:, 0], x[permutation, 1]]), np.column_stack([y[:, 0], y[permutation, 1]])
    # return twin_stats_or_nan(x, y)   # [2026-11-18 replaced: --variance (default sandwich)]
    return twin_stats_or_nan(x, y, VARIANCE, warn=False)


def with_direction_test(row):
    """[2026-11-22] Exact variance: the package direction test z_dir for both directions (the sandwich version was removed 2026-12-03)."""
    if VARIANCE == "exact" and "rho_dag_xy" in row:                 # [2026-11-22] exact SDs + jackknife covariance (package z_dir)
        for d in ("xy", "yx"):
            row[f"z_dir_{d}"] = z_dir(row[f"rho_dag_{d}"], row["rho_s"], row[f"sigma_dag_{d}"], row["sigma_rho_s"], row[f"cov_dir_{d}"])
    # if VARIANCE == "sandwich" and "rho_dag_xy" in row:      [2026-12-03 removed: sandwich variance]
        # for d in ("xy", "yx"):
            # # row[f"z_dir_{d}"] = (abs(row[f"rho_dag_{d}"]) - abs(row["C"])) / np.sqrt(row[f"sigma_dag_{d}"] ** 2 + row["sigma_C"] ** 2)   # [2026-11-18 renamed: C -> rho_s]
            # row[f"z_dir_{d}"] = (abs(row[f"rho_dag_{d}"]) - abs(row["rho_s"])) / np.sqrt(row[f"sigma_dag_{d}"] ** 2 + row["sigma_rho_s"] ** 2)
    return row


def single_state(job):
    """Row of statistics for one single-state simulation file; job = (topology, path of the .csv.gz file)."""
    topology, path = job
    name = os.path.basename(path)
    row = dict(topology=topology, system="single_state", set_id=int(re.match(r"df_row_(\d+)_", name).group(1)) // 3, file1=name, file2="")
    clones, data = read_sisters(path)
    # return {**row, "N": len(clones), **stats_of(data)}   # [2026-11-17 replaced: twin subset (--n-twins) and the cross-time z-scores (--direction)]
    twins = twin_subset(data)
    # return {**row, "N": len(twins[GENES[0]]), **stats_of(twins), **(direction_stats(data) if DIRECTION else {})}   # [2026-11-18 replaced: + z_dir]
    return with_direction_test({**row, "N": len(twins[GENES[0]]), **stats_of(twins), **(direction_stats(data) if DIRECTION else {})})


def two_state(job):
    """Row of statistics for a two-state system made of two single-state files; job = (topology, path of file1, path of file2)."""
    topology, path1, path2 = job
    name1, name2 = os.path.basename(path1), os.path.basename(path2)
    clones1, data1 = read_sisters(path1)
    clones2, data2 = read_sisters(path2)
    half = len(clones1) // 2                                    # lower half of the clone ids from file1, upper half from file2
    # merged = {g: np.vstack([data1[g][:half], data2[g][half:]]) for g in GENES}   # [2026-11-17 replaced: also the t1 arrays (same clones)]
    merged = {k: np.vstack([data1[k][:half], data2[k][half:]]) for k in data1}
    row = dict(topology=topology, system="two_state", set_id=-1, file1=name1, file2=name2)
    # return {**row, "N": len(merged[GENES[0]]), **stats_of(merged)}   # [2026-11-17 replaced: twin subset and cross-time z-scores]
    twins = twin_subset(merged)
    # return {**row, "N": len(twins[GENES[0]]), **stats_of(twins), **(direction_stats(merged) if DIRECTION else {})}   # [2026-11-18 replaced: + z_dir]
    return with_direction_test({**row, "N": len(twins[GENES[0]]), **stats_of(twins), **(direction_stats(merged) if DIRECTION else {})})


def safe(function, job):
    """Run function(job); a file that cannot be read (for example an empty file) gives an error row instead of stopping the whole run."""
    try:
        return function(job)
    except Exception as error:                                  # keep going; report at the end
        return {"topology": job[0], "system": function.__name__, "file1": str(job[1:]), "error": str(error)}


def run(job):
    """Worker entry point of the process pool: job = (function, its argument)."""
    function, payload = job
    return safe(function, payload)


if __name__ == "__main__":
    project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    figure_data = os.path.join(project, "final_figure_data", "parameter_scan")
    ap = argparse.ArgumentParser()
    ap.add_argument("--topologies", nargs="+", default=TOPOLOGIES, choices=TOPOLOGIES)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first n single-state files and n pairs per topology (testing)")
    ap.add_argument("--break-twins", action="store_true", help="random-pair control: destroy the twin structure (see header)")
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--pairs-dir", default=os.path.join(figure_data, "input_folder"))
    ap.add_argument("--out", default=None, help="default analysis_data/twin_covariance_decomposition_z_scores[_random_pairs].csv")
    ap.add_argument("--n-twins", type=int, default=None, help="twin pairs at t2 for the twin z-scores (default all 6,000); [2026-11-17]")
    ap.add_argument("--direction", action="store_true", help="also the cross-time z-scores z_dag_xy, z_dag_yx from all clones; [2026-11-17]")
    # ap.add_argument("--variance", default="sandwich", choices=["sandwich", "package"], help="[2026-11-18] standard deviations of the z-scores (twinfer variance option)")   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # ap.add_argument("--variance", default="exact", choices=["exact", "sandwich", "package"], help=...)      [2026-12-03 replaced: sandwich removed]
    ap.add_argument("--variance", default="exact", choices=["exact", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = package default)")
    args = ap.parse_args()
    VARIANCE = args.variance
    BREAK_TWINS = args.break_twins
    N_TWINS, DIRECTION = args.n_twins, args.direction
    if args.out is None:
        # name = "twin_covariance_decomposition_z_scores" + ("_random_pairs" if BREAK_TWINS else "") + ".csv"   # [2026-11-17 replaced: tags for --n-twins / --direction]
        name = ("twin_covariance_decomposition_z_scores" + ("_random_pairs" if BREAK_TWINS else "") + (f"_{N_TWINS}_twins" if N_TWINS else "")
                + ("_direction" if DIRECTION else "") + ".csv")
        args.out = os.path.join(figure_data, "analysis_data", name)

    jobs = []                                                   # one job per single-state file and per two-state pair
    for topology in args.topologies:
        complete = os.path.join(args.simulation_dir, "parameter_scan_complete", topology)
        singles = sorted(f for f in os.listdir(complete) if f.endswith(".csv.gz"))[:args.limit]
        jobs += [(single_state, (topology, os.path.join(complete, f))) for f in singles]
        pairs = pd.read_csv(os.path.join(args.pairs_dir, f"two_state_pairs_{topology}.csv")).head(args.limit)
        minimal = os.path.join(args.simulation_dir, "parameter_scan_minimal", topology)
        jobs += [(two_state, (topology, os.path.join(minimal, a), os.path.join(minimal, b))) for a, b in zip(pairs.file1, pairs.file2)]
    print(f"{len(jobs)} systems, {args.jobs} processes", flush=True)

    with mp.Pool(args.jobs) as pool:
        rows = pool.map(run, jobs, chunksize=20)
    table = pd.DataFrame(rows)
    if "error" in table:
        failed = table[table.error.notna()]
        print(f"{len(failed)} systems failed, e.g.\n{failed.head(3).to_string()}")
        table = table[table.error.isna()].drop(columns="error")
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(table)} rows")
