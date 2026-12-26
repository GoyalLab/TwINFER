"""z-scores of the four heterogeneity_vs_regulation scenarios for different numbers of twin pairs.

Makes  : one row per scenario x replicate x number of twin pairs (N) with z_rho, z_rho_s, z_rho_Delta. The figure uses N = 3000; the other N
         are used by extended_figures/.
Input  : <simulation-dir>/merged_12k/<configuration>.tar.gz, systems of 12,000 clones (time_step 20 h; clone_id = twin pair, replicate 1 / 2 = the
         sisters). Replicate k = clones 0-5999 of system k, replicate k + 100 = its clones 6000-11999.
Output : analysis_data/twin_covariance_decomposition_z_scores.csv
Design : single state = one simulation of A_B or A_to_B; two states = 3,000 random twin pairs of <network>_low_k_on + 3,000 of <network>_high_k_on.
         The 6,000 twin pairs of a replicate are put in a fixed random order and the first N are scored, so smaller N are subsets of larger N.
         For N = 12,000 the twin pairs of replicate k + 100 are added behind those of replicate k.
Run    : python twin_covariance_decomposition_z_scores.py [--reps 0-99] [--n-twins 250 500 ... 12000] [--jobs 8] [--simulation-dir DIR] [--out CSV]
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

from twinfer.inference.covariance_decomposition_z_scores import sister_arrays, twin_stats      # the statistics (shared by all figures)

# %% Settings
N_CLONES = 6000                 # twin pairs per simulation
TIME_STEP = 20                  # hours after division used for the analysis
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
DEFAULT_N_TWINS = [250, 500, 1000, 1500, 2000, 2500, 3000, 6000, 12000]
VARIANCE = "exact"  # variance of the z-scores (--variance: exact / normal_approximation); set in main(), inherited by the workers
SECOND_REP_OFFSET = 100  # N = 12000: replicate rep + 100 is stacked behind replicate rep (reps 0-99 use 100-199)

# scenario name -> (kind, source); the index in this list is part of the random seeds
SCENARIOS = [
    ("A_B (single state)",   "single", ["A_B"]),
    ("A_to_B (single state)", "single", ["A_to_B"]),
    ("A_B (two states)",     "two_state", ["A_B_low_k_on", "A_B_high_k_on"]),
    ("A_to_B (two states)",  "two_state", ["A_to_B_low_k_on", "A_to_B_high_k_on"]),
]


# %% Functions
# ---------------------------------------------------------------- reading the simulations
# The systems are read once per archive (gzip has no random access) and only the sister arrays at TIME_STEP are kept.
MERGED_FOLDER = "merged_12k"
SYSTEMS = {}                    # {archive: {system k: {gene: (12000, 2) array}}}, filled in main() before the workers start


def load_merged_archive(job):
    """(archive path, wanted system indices) -> (archive name, {k: {gene: (12000, 2)}}) at TIME_STEP; one sequential pass over the archive."""
    path, wanted = job
    systems = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members are read in order, nothing is extracted to disk
        for member in tar:
            match = re.search(r"system_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it (~46 MB) into memory first
            table = pd.read_csv(raw, usecols=["time_step", "gene_1_mRNA", "gene_2_mRNA", "replicate", "clone_id"])
            clones, arrays = sister_arrays(table, GENES, TIME_STEP)
            if not np.array_equal(clones, np.arange(2 * N_CLONES)):   # both halves complete: clone ids 0-11999
                raise ValueError(f"{path} {member.name}: expected clone ids 0-{2 * N_CLONES - 1}")
            systems[int(match.group(1))] = arrays
            if len(systems) == len(wanted):
                break                                                  # the remaining members are not needed
    missing = sorted(set(wanted) - set(systems))
    if missing:
        raise FileNotFoundError(f"{path}: systems {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return os.path.basename(path)[: -len(".tar.gz")], systems


def merged_sisters(config, rep):
    """Replicate rep of a configuration, taken from the merged systems: rep < 100 = first half of system rep, rep >= 100 = second half of rep - 100."""
    system, half = (rep, 0) if rep < SECOND_REP_OFFSET else (rep - SECOND_REP_OFFSET, 1)
    arrays = SYSTEMS[config][system]
    rows = slice(half * N_CLONES, (half + 1) * N_CLONES)
    return {g: arrays[g][rows] for g in GENES}


def scenario_data(sim_dir, kind, source, rep, seed_index):
    """The 6,000 twin pairs of one scenario and replicate, as {gene: (6000, 2)}."""
    if kind == "single":
        return merged_sisters(source[0], rep)
    # two states: half the twins from the low-k_on simulation, half from the high-k_on one
    low, high = [merged_sisters(c, rep) for c in source]
    rng = np.random.RandomState(rep * 10 + seed_index)
    pick_low = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    pick_high = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    return {g: np.vstack([low[g][pick_low], high[g][pick_high]]) for g in GENES}


# ---------------------------------------------------------------- one replicate
def analyse_replicate(args):
    """Score every scenario of one replicate for the given numbers of twin pairs (more than 6,000 stack a second replicate behind the first); returns the rows."""
    sim_dir, rep, n_twins = args
    rows = []
    for seed_index, (name, kind, source) in enumerate(SCENARIOS):
        data = scenario_data(sim_dir, kind, source, rep, seed_index)
        order = np.random.RandomState(rep * 100 + seed_index + 12345).permutation(N_CLONES)
        if max(n_twins) > N_CLONES:  # more than 6,000 twin pairs: replicate rep + SECOND_REP_OFFSET (an independent
            second_rep = rep + SECOND_REP_OFFSET      # simulation of the same configuration) is stacked behind; N <= 6000 stay subsets of rep alone
            second = scenario_data(sim_dir, kind, source, second_rep, seed_index)
            data = {g: np.vstack([data[g], second[g]]) for g in GENES}
            order = np.concatenate([order, N_CLONES + np.random.RandomState(second_rep * 100 + seed_index + 12345).permutation(N_CLONES)])
        for n in n_twins:
            assert n <= len(order), f"N = {n} is more than the {len(order)} twin pairs available"
            chosen = order[:n]
            stats = twin_stats(data["gene_1_mRNA"][chosen], data["gene_2_mRNA"][chosen], variance=VARIANCE)
            rows.append(dict(scenario=name, rep=rep, N=n, **stats))
    return rows


def main():
    """Score SCENARIOS and write the table."""
    global VARIANCE
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "heterogeneity_vs_regulation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99", help="replicate range, e.g. 0-99 or 5")
    ap.add_argument("--n-twins", type=int, nargs="+", default=DEFAULT_N_TWINS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", "twin_covariance_decomposition_z_scores.csv"))
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    a = ap.parse_args()
    VARIANCE = a.variance
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    reps = list(range(int(lo), int(hi) + 1))
    # read every needed system once, before the workers start (fork shares SYSTEMS)
    archives = sorted({c for _, _, source in SCENARIOS for c in source})
    load_jobs = [(os.path.join(a.simulation_dir, MERGED_FOLDER, f"{name}.tar.gz"), set(reps)) for name in archives]
    with mp.Pool(min(a.jobs, len(load_jobs))) as pool:
        SYSTEMS.update(pool.map(load_merged_archive, load_jobs, chunksize=1))
    print(f"read {len(reps)} systems from each of {len(archives)} archives in {os.path.join(a.simulation_dir, MERGED_FOLDER)}")
    jobs = [(a.simulation_dir, rep, a.n_twins) for rep in reps]
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse_replicate, jobs, chunksize=1)
    table = pd.DataFrame([row for rows in results for row in rows])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")


# %% Main
if __name__ == "__main__":
    main()
