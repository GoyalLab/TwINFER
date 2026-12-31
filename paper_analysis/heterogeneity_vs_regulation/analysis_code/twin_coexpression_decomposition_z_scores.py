"""z-scores of the four heterogeneity_vs_regulation scenarios for different numbers of twin pairs.

Makes  : one row per scenario x replicate x number of twin pairs (N) with z_rho, z_rho_s, z_rho_Delta. The figure uses N = 3000; the other N
         are used by extended_figures/.
Input  : <simulation-dir>/<configuration>.tar.gz, replicates of 12,000 clones (time_step 20 h; clone_id = twin pair, replicate 1 / 2 = the
         sisters).
Output : analysis_data/twin_coexpression_decomposition_z_scores.csv
Design : single state = one simulation of X_Y or X_to_Y; two states = 3,000 random twin pairs of <network>_low_k_on + 3,000 of <network>_high_k_on.
         The first 6,000 twin pairs of a replicate are put in a fixed random order and the first N are scored, so smaller N are subsets of larger N.
         For N = 12,000 the other 6,000 twin pairs of the replicate are added behind them.
Run    : python3 twin_coexpression_decomposition_z_scores.py [--replicates 0-99] [--n-twins 250 500 ... 12000] [--jobs 8] [--simulation-dir DIR] [--out CSV]
                [--variance exact | normal_approximation]
"""
# %% Imports
import sys
import argparse
import io
import multiprocessing as mp
import os
import re
import tarfile

import numpy as np
import pandas as pd

from twinfer.inference.analytical_z_scores import twin_stats
from twinfer.inference.coexpression_decomposition_z_scores import sister_arrays

# %% Settings
N_CLONES = 6000                 # half of the 12,000 twin pairs of a replicate
TIME_STEP = 20                  # hours after division used for the analysis
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
DEFAULT_N_TWINS = [250, 500, 1000, 1500, 2000, 2500, 3000, 6000, 12000]
VARIANCE = "exact"  # variance of the z-scores (--variance: exact / normal_approximation); set in main(), inherited by the workers
SECOND_HALF_SEED = 100  # added to the replicate number in the random seeds of the second half of the twin pairs

# scenario name -> (kind, source); the index in this list is part of the random seeds
SCENARIOS = [
    ("X_Y (single state)",   "single", ["X_Y"]),
    ("X_to_Y (single state)", "single", ["X_to_Y"]),
    ("X_Y (two states)",     "two_state", ["X_Y_low_k_on", "X_Y_high_k_on"]),
    ("X_to_Y (two states)",  "two_state", ["X_to_Y_low_k_on", "X_to_Y_high_k_on"]),
]


# %% Functions
# ---------------------------------------------------------------- reading the simulations
# The replicates are read once per archive (gzip has no random access) and only the sister arrays at TIME_STEP are kept.
REPLICATES = {}                    # {archive: {replicate k: {gene: (12000, 2) array}}}, filled in main() before the workers start


def load_archive(job):
    """(archive path, wanted replicate indices) -> (archive name, {k: {gene: (12000, 2)}}) at TIME_STEP; one sequential pass over the archive."""
    path, wanted = job
    replicates = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members are read in order, nothing is extracted to disk
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it (~46 MB) into memory first
            table = pd.read_csv(raw, usecols=["time_step", "gene_1_mRNA", "gene_2_mRNA", "replicate", "clone_id"])
            clones, arrays = sister_arrays(table, GENES, TIME_STEP)
            if not np.array_equal(clones, np.arange(2 * N_CLONES)):   # complete: clone ids 0-11999
                raise ValueError(f"{path} {member.name}: expected clone ids 0-{2 * N_CLONES - 1}")
            replicates[int(match.group(1))] = arrays
            if len(replicates) == len(wanted):
                break                                                  # the remaining members are not needed
    missing = sorted(set(wanted) - set(replicates))
    if missing:
        raise FileNotFoundError(f"{path}: replicates {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return os.path.basename(path)[: -len(".tar.gz")], replicates


def scenario_data(kind, source, replicate, half, seed_index):
    """6,000 twin pairs of one scenario and replicate, as {gene: (6000, 2)}: the first (half = 0) or second (half = 1) half of its clones."""
    rows = slice(half * N_CLONES, (half + 1) * N_CLONES)
    states = [{g: REPLICATES[c][replicate][g][rows] for g in GENES} for c in source]
    if kind == "single":
        return states[0]
    # two states: half the twins from the low-k_on simulation, half from the high-k_on one
    low, high = states
    rng = np.random.RandomState((replicate + half * SECOND_HALF_SEED) * 10 + seed_index)
    pick_low = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    pick_high = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    return {g: np.vstack([low[g][pick_low], high[g][pick_high]]) for g in GENES}


# ---------------------------------------------------------------- one replicate
def analyse_replicate(args):
    """Score every scenario of one replicate for the given numbers of twin pairs (more than 6,000 add the second half of its clones); returns the rows."""
    replicate, n_twins = args
    rows = []
    for seed_index, (name, kind, source) in enumerate(SCENARIOS):
        halves = (0, 1) if max(n_twins) > N_CLONES else (0,)       # N <= 6000 stay subsets of the first half
        parts = [scenario_data(kind, source, replicate, half, seed_index) for half in halves]
        data = {g: np.vstack([part[g] for part in parts]) for g in GENES}
        order = np.concatenate([half * N_CLONES + np.random.RandomState((replicate + half * SECOND_HALF_SEED) * 100 + seed_index + 12345).permutation(N_CLONES)
                                for half in halves])
        for n in n_twins:
            assert n <= len(order), f"N = {n} is more than the {len(order)} twin pairs available"
            chosen = order[:n]
            stats = twin_stats(data["gene_1_mRNA"][chosen], data["gene_2_mRNA"][chosen], variance=VARIANCE)
            rows.append(dict(scenario=name, replicate=replicate, N=n, **{k: v for k, v in stats.items() if k not in ("n_eff", "n_shuffles_used")}))
    return rows


def main():
    """Score SCENARIOS and write the table."""
    global VARIANCE
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "heterogeneity_vs_regulation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", default="0-99", help="replicates to score, e.g. 0-99 or 5")
    ap.add_argument("--n-twins", type=int, nargs="+", default=DEFAULT_N_TWINS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", "twin_coexpression_decomposition_z_scores.csv"))
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    a = ap.parse_args()
    VARIANCE = a.variance
    lo, hi = a.replicates.split("-") if "-" in a.replicates else (a.replicates, a.replicates)
    replicates = list(range(int(lo), int(hi) + 1))
    # read every needed replicate once, before the workers start (fork shares REPLICATES)
    archives = sorted({c for _, _, source in SCENARIOS for c in source})
    load_jobs = [(os.path.join(a.simulation_dir, f"{name}.tar.gz"), set(replicates)) for name in archives]
    with mp.Pool(min(a.jobs, len(load_jobs))) as pool:
        REPLICATES.update(pool.map(load_archive, load_jobs, chunksize=1))
    print(f"read {len(replicates)} replicates from each of {len(archives)} archives in {a.simulation_dir}")
    jobs = [(replicate, a.n_twins) for replicate in replicates]
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse_replicate, jobs, chunksize=1)
    table = pd.DataFrame([row for rows in results for row in rows])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")


# %% Main
if __name__ == "__main__":
    main()
