"""z-scores of every system of the parameter scan (single-state simulations and two-state systems).

Makes  : one row per system with z_rho, z_rho_s, z_rho_Delta; with --direction also the twin cross-correlations and z-scores (rho_dag_xy, z_rho_dag_xy, ...)
Input  : simulation_data/parameter_scan_complete/<network>/df_row_*.csv.gz  single-state systems, one file of 6,000 twin pairs per parameter set
         simulation_data/parameter_scan_minimal/<network>/                 the files named in the pair lists
         input_folder/two_state_pairs_<network>.csv                        pairs of simulations that form the two-state systems
         Networks: X_Y (no link), X_to_Y (1 -> 2), X_and_Y (1 <-> 2), X_rep_Y (1 -| 2).
Output : analysis_data/twin_coexpression_decomposition_z_scores[_random_pairs][_<N>_twins][_direction].csv, named after the options.
         A system in which a gene has no variance gets empty statistics.
Design : a two-state system = 3,000 twin pairs of file1 + 3,000 of file2.
         --n-twins N    the twin z-scores use N twin pairs at t2 = 20 h (the first N of a fixed random order, seed 101010)
         --direction    one sister of every clone at t1 = 1 h (random, seed 202020), the other at t2, for all 6,000 clones; the clones of the twin
                        z-scores are among them
         --break-twins  random-pair control: the second sister is taken from another clone (fixed permutation, seed 12345)
Run    : the figure uses
         python3 twin_coexpression_decomposition_z_scores.py --n-twins 3000 --direction
         python3 twin_coexpression_decomposition_z_scores.py --n-twins 3000 --break-twins
         python3 twin_coexpression_decomposition_z_scores.py --n-twins 3000 --direction --break-twins
         further options: [--topologies X_Y ...] [--jobs 8] [--limit n (first n systems, for testing)] [--simulation-dir DIR] [--pairs-dir DIR] [--out CSV]
         About 8 CPU hours for the 200,000 systems.
"""
# %% Imports
import sys
import argparse
import multiprocessing as mp
import os
import re

import numpy as np
import pandas as pd

from twinfer.inference.analytical_z_scores import average_rank, twin_stats
from twinfer.inference.coexpression_decomposition_z_scores import sister_arrays
from twinfer.inference.numerical_z_scores import twin_cross_correlation_jackknife_twin_pairs

# %% Settings
TOPOLOGIES = ["X_Y", "X_to_Y", "X_and_Y", "X_rep_Y"]
TIME_STEP = 20
BREAK_TWINS = False                 # set from --break-twins in main(); inherited by the worker processes
SEED_BREAK = 12345
# twin subset and twin cross-correlation (set from --n-twins / --direction in main(); inherited by the worker processes)
N_TWINS = None                      # twin pairs at t2 used for z_rho, z_rho_s, z_rho_Delta (None = all clones)
DIRECTION = False                   # also z_rho_dag_xy, z_rho_dag_yx from ALL clones (one sister at T1, the other at TIME_STEP)
T1 = 1
SEED_TWINS, SEED_DIRECTION = 101010, 202020
VARIANCE = "exact"  # variance of the z-scores (--variance: exact / normal_approximation); set in main(), inherited by the workers
GENES = ["gene_1_mRNA", "gene_2_mRNA"]


# %% Functions
# ---------------------------------------------------------------- reading the simulations
def read_sisters(path):
    """-> (clone ids, {gene: (n_twins, 2) array}) at TIME_STEP, rows ordered by clone_id, columns = sister 1, 2.
    With DIRECTION also the t1 arrays: {gene: (n_twins, 2)} at T1 in the same clone order, under the key (gene, "t1")."""
    table = pd.read_csv(path, usecols=["clone_id", "replicate", "time_step"] + GENES)
    clones, data = sister_arrays(table, GENES, TIME_STEP)
    if DIRECTION:
        clones1, data1 = sister_arrays(table, GENES, T1)
        assert np.array_equal(clones, clones1), f"clones differ between time steps {T1} and {TIME_STEP} in {path}"
        data.update({(g, "t1"): data1[g] for g in GENES})
    return clones, data


def direction_stats(data):
    """Twin cross-correlations of ALL clones of the system: one sister (chosen at random, seed SEED_DIRECTION) measured at t1 and the
    other at t2. rho_dag_xy = Spearman(X at t1, Y at t2), rho_dag_yx = Spearman(Y at t1, X at t2), z_rho_dag = rho_dag * sqrt(N_cross - 1)."""
    x1, y1, x2, y2 = data[(GENES[0], "t1")], data[(GENES[1], "t1")], data[GENES[0]], data[GENES[1]]
    n = len(x1)
    first = np.random.RandomState(SEED_DIRECTION).randint(0, 2, n)            # sister measured at t1 (0 or 1); the other one at t2
    rows = np.arange(n)
    a = {"x": x1[rows, first], "y": y1[rows, first]}
    partner = derangement(n, SEED_BREAK) if BREAK_TWINS else rows               # random pairs: the t2 sister of another clone (same permutation for both genes)
    b = {"x": x2[partner, 1 - first[partner]], "y": y2[partner, 1 - first[partner]]}
    out = {"N_cross": n}
    for d, (u, v) in {"xy": (a["x"], b["y"]), "yx": (a["y"], b["x"])}.items():
        r = np.corrcoef(average_rank(u), average_rank(v))[0, 1] if np.std(u) > 0 and np.std(v) > 0 else np.nan
        if VARIANCE == "exact":  # exact re-pairing SD (standardised ranks): 1 / sqrt(n - 1)
            out[f"rho_dag_{d}"], out[f"sigma_rho_dag_{d}"], out[f"z_rho_dag_{d}"] = r, 1 / np.sqrt(n - 1), r * np.sqrt(n - 1)
        else:
            out[f"rho_dag_{d}"], out[f"z_rho_dag_{d}"] = r, r * np.sqrt(n - 1)
    if VARIANCE == "exact":
        keep = twin_keep(n)
        twins, twin_partner = paired_twins(twin_subset(data))
        out.update(twin_cross_correlation_jackknife_twin_pairs(
            rows, np.column_stack((a["x"], a["y"])), np.column_stack((b["x"], b["y"])),
            keep, twins, cross_partner=partner if BREAK_TWINS else None, twin_partner=twin_partner))
    return out


def twin_keep(n):
    """Clone indices used by twin_subset (same rule, so the jackknife uses exactly the twin pairs of the twin statistics)."""
    if N_TWINS is None or N_TWINS >= n:
        return np.arange(n)
    return np.sort(np.random.RandomState(SEED_TWINS).permutation(n)[:N_TWINS])


def twin_subset(data):
    """The first N_TWINS clones of a fixed random order (seed SEED_TWINS) for the twin statistics at t2; all clones when N_TWINS is None."""
    n = len(data[GENES[0]])
    if N_TWINS is None or N_TWINS >= n:
        return {g: data[g] for g in GENES}
    keep = twin_keep(n)
    return {g: data[g][keep] for g in GENES}


def derangement(n, seed):
    """Random permutation of range(n) without fixed points."""
    if n < 2:
        raise ValueError("Breaking twin pairs requires at least two clones.")
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(n)
    while (permutation == np.arange(n)).any():
        permutation = rng.permutation(n)
    return permutation


def paired_twins(data):
    """Use the same pairs at t2 for the observed statistic and every deletion."""
    twins = np.stack([data[g] for g in GENES], axis=2)
    permutation = None
    if BREAK_TWINS:
        permutation = derangement(len(twins), SEED_BREAK)
        twins[:, 1] = twins[permutation, 1]
    return twins, permutation


def stats_of(data):
    """Single-time statistics of the selected pairs at t2."""
    twins, _ = paired_twins(data)
    stats = twin_stats(twins[:, :, 0], twins[:, :, 1], VARIANCE)
    return {k: v for k, v in stats.items() if k not in ("n_eff", "n_shuffles_used")}


def single_state(job):
    """Row of statistics for one single-state simulation file; job = (topology, path of the .csv.gz file)."""
    topology, path = job
    name = os.path.basename(path)
    row = dict(topology=topology, system="single_state", set_id=int(re.match(r"df_row_(\d+)_", name).group(1)) // 3, file1=name, file2="")
    _, data = read_sisters(path)
    twins = twin_subset(data)
    return {**row, "N": len(twins[GENES[0]]), **stats_of(twins), **(direction_stats(data) if DIRECTION else {})}


def two_state(job):
    """Row of statistics for a two-state system made of two single-state files; job = (topology, path of file1, path of file2)."""
    topology, path1, path2 = job
    name1, name2 = os.path.basename(path1), os.path.basename(path2)
    clones1, data1 = read_sisters(path1)
    _, data2 = read_sisters(path2)
    half = len(clones1) // 2                                    # lower half of the clone ids from file1, upper half from file2
    combined = {k: np.vstack([data1[k][:half], data2[k][half:]]) for k in data1}
    row = dict(topology=topology, system="two_state", set_id=-1, file1=name1, file2=name2)
    twins = twin_subset(combined)
    return {**row, "N": len(twins[GENES[0]]), **stats_of(twins), **(direction_stats(combined) if DIRECTION else {})}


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


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "parameter_scan")
    ap = argparse.ArgumentParser()
    ap.add_argument("--topologies", nargs="+", default=TOPOLOGIES, choices=TOPOLOGIES)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first n single-state files and n pairs per topology (testing)")
    ap.add_argument("--break-twins", action="store_true", help="random-pair control: destroy the twin structure (see header)")
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--pairs-dir", default=os.path.join(figure_data, "input_folder"))
    ap.add_argument("--out", default=None, help="default analysis_data/twin_coexpression_decomposition_z_scores[_random_pairs].csv")
    ap.add_argument("--n-twins", type=int, default=None, help="twin pairs at t2 for the twin z-scores (default all 6,000)")
    ap.add_argument("--direction", action="store_true", help="also the twin cross-correlation z-scores z_rho_dag_xy, z_rho_dag_yx from all clones")
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    args = ap.parse_args()
    VARIANCE = args.variance
    BREAK_TWINS = args.break_twins
    N_TWINS, DIRECTION = args.n_twins, args.direction
    if args.out is None:
        name = ("twin_coexpression_decomposition_z_scores" + ("_random_pairs" if BREAK_TWINS else "") + (f"_{N_TWINS}_twins" if N_TWINS else "")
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
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(table)} rows")
