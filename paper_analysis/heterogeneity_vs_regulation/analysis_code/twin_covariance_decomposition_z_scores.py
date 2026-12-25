"""Twin covariance decomposition z-scores for the four heterogeneity_vs_regulation scenarios (Figure 2).

Figure   : heterogeneity_vs_regulation (A,B vs A->B; single state and two states).
Used for : the z_rho / z_rho_s / z_rho_Delta box plots (plot_code/plot_z_scores_twins.py, N = 3000 twin pairs) and, in extended_figures/,
           the effect of the number of twin pairs (size_effect), the shuffle nulls, the effect of time, dropout and capture thinning.

Input    : default (--source merged): the 12,000-clone systems <simulation-dir>/merged_12k/<config>.tar.gz (made by
           simulation_code/simulate_12k_systems.py; system k = replicate k = clones 0-5999, followed by replicate k + 100 = clones 6000-11999).
           --source replicates: the earlier 6,000-clone simulations, final_figure_data/heterogeneity_vs_regulation/simulation_data/
           single_and_two_state_simulations/<config>/df_rows_*_ncells_6000_<config>_rep_<n>_<id>.csv; gives the same table (only the stored data have them).
           Only time_step == 20 h is used (columns time_step, clone_id, replicate, gene_1_mRNA, gene_2_mRNA).
           clone_id = twin pair, replicate (1, 2) = the two sisters.
Output   : analysis_data/twin_covariance_decomposition_z_scores.csv, one row per scenario x replicate x number of twin pairs (N).

Scenarios (rep = 0..99 by default)
  A_B (single state)     A_B                               A_to_B (single state)   A_to_B
  A_B (two states)       3,000 twins from A_B_low_k_on + 3,000 from A_B_high_k_on (random clones, same replicate number)
  A_to_B (two states)    same with A_to_B_low_k_on / A_to_B_high_k_on
For each scenario and replicate the 6,000 twin pairs are put in one fixed random order and the first N are used,
so the designs with fewer twin pairs are subsets of the larger ones.
N = 12,000: the 6,000 twin pairs of replicate rep + 100 (an independent simulation of the same configuration; two states: its own
3,000 low + 3,000 high k_on twins) are stacked behind those of replicate rep, so N = 12,000 contains the N = 6,000 set; N <= 6,000 are unchanged.
The figure uses N = 3000 (3000 twin pairs at t2 of the 12,000-clone design).

--variance exact (default): package SDs for z_rho and z_rho_s, the exact within-clone SD for z_rho_Delta (normal p if n_eff >= 20, else exact
           shuffle p); twin-clone cells only. --variance normal_approximation uses 1 / sqrt(number of twin pairs) for z_rho_Delta.



Requires : numpy, pandas, twinfer. Reading the six archives takes most of the time; the replicates are scored in --jobs processes.
Usage    : python twin_covariance_decomposition_z_scores.py [--reps 0-99] [--n-twins 250 500 1000 3000 6000] [--jobs 8]
                                                          [--simulation-dir DIR] [--out CSV] [--variance exact|normal_approximation] [--source merged|replicates]
           (defaults: final_figure_data/heterogeneity_vs_regulation/{simulation_data, analysis_data}, N = 250 500 1000 1500 2000 2500 3000 6000 12000)
"""
# %% Imports
import sys
import argparse
import glob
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

# scenario name -> (kind, source). Index in this list is part of the random seeds (drift scenarios use 7).
SCENARIOS = [
    ("A_B (single state)",   "single", ["A_B"]),
    ("A_to_B (single state)", "single", ["A_to_B"]),
    ("A_B (two states)",     "two_state", ["A_B_low_k_on", "A_B_high_k_on"]),
    ("A_to_B (two states)",  "two_state", ["A_to_B_low_k_on", "A_to_B_high_k_on"]),
]
DRIFT_SCENARIOS = [  # used by twin_covariance_decomposition_z_scores_drift.py (seed index DRIFT_SEED_INDEX)
    ("A_B (drift)",          "drift", ["A_B"]),
    ("A_to_B (drift)",       "drift", ["A_to_B"]),
]
DRIFT_SEED_INDEX = 7


# %% Functions
# ---------------------------------------------------------------- reading the simulations
def read_sisters(path):
    """-> {gene: (N_CLONES, 2) array of mRNA counts at TIME_STEP}, rows ordered by clone_id, columns = sister 1, 2."""
    table = pd.read_csv(path, usecols=["time_step", "gene_1_mRNA", "gene_2_mRNA", "replicate", "clone_id"])
    return sister_arrays(table, GENES, TIME_STEP)[1]


# %% Run
# The 12,000-clone systems (simulation_data/merged_12k/<config>.tar.gz, made by paper_analysis/merge_simulations_12k.py) are the
# default input: system k = replicate k (clones 0-5999) followed by replicate k + 100 (clones 6000-11999). They are read once per archive
# (gzip has no random access) and only the sister arrays at TIME_STEP are kept; --source replicates reads the 6,000-clone files as before.
SOURCE = "merged"               # --source; set in main(), inherited by the workers
MERGED_FOLDER = "merged_12k"
SYSTEMS = {}                    # {archive: {system k: {gene: (12000, 2) array}}}, filled in main() before the workers start


def archive_name(kind, config):
    """Archive of a simulated configuration: <config> for the single / two-state sets, drift_<network> for the drift set."""
    return f"drift_{config}" if kind == "drift" else config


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


def merged_sisters(kind, config, rep):
    """Replicate rep of a configuration, taken from the merged systems: rep < 100 = first half of system rep, rep >= 100 = second half of rep - 100."""
    system, half = (rep, 0) if rep < SECOND_REP_OFFSET else (rep - SECOND_REP_OFFSET, 1)
    arrays = SYSTEMS[archive_name(kind, config)][system]
    rows = slice(half * N_CLONES, (half + 1) * N_CLONES)
    return {g: arrays[g][rows] for g in GENES}


def find_single_state_file(sim_dir, config, rep):
    """Newest file of this replicate (the folder can hold more than one run of the same replicate number)."""
    pattern = re.compile(rf"^df_rows_.*_ncells_{N_CLONES}_{config}_rep_{rep}_[0-9a-f]{{8}}\.csv$")
    folder = os.path.join(sim_dir, "single_and_two_state_simulations", config)
    files = [f for f in os.listdir(folder) if pattern.match(f)]
    if not files:
        raise FileNotFoundError(f"{config} replicate {rep} in {folder}")
    files.sort(key=lambda f: os.path.getmtime(os.path.join(folder, f)))
    return os.path.join(folder, files[-1])


def find_drift_file(sim_dir, network, rep):
    """Path of the single drift simulation file of a network and replicate; raise if there is not exactly one."""
    files = glob.glob(os.path.join(sim_dir, "drift_lowhigh_Kramp", network,
                                   f"df_*_ncells_{N_CLONES}_{network}_drift_lowhigh_Kramp_rep_{rep}_*.csv"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one drift file for {network} replicate {rep}, found {len(files)}")
    return files[0]


def scenario_data(sim_dir, kind, source, rep, seed_index):
    """The 6,000 twin pairs of one scenario and replicate, as {gene: (6000, 2)}."""
    if SOURCE == "merged":  # same replicate, read from the 12,000-clone systems
        if kind in ("single", "drift"):
            return merged_sisters(kind, source[0], rep)
        low, high = [merged_sisters(kind, c, rep) for c in source]
        rng = np.random.RandomState(rep * 10 + seed_index)   # the same picks as below
        pick_low = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
        pick_high = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
        return {g: np.vstack([low[g][pick_low], high[g][pick_high]]) for g in GENES}
    if kind == "single":
        return read_sisters(find_single_state_file(sim_dir, source[0], rep))
    if kind == "drift":
        return read_sisters(find_drift_file(sim_dir, source[0], rep))
    # two states: half the twins from the low-k_on simulation, half from the high-k_on one
    low, high = [read_sisters(find_single_state_file(sim_dir, c, rep)) for c in source]
    rng = np.random.RandomState(rep * 10 + seed_index)
    pick_low = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    pick_high = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    return {g: np.vstack([low[g][pick_low], high[g][pick_high]]) for g in GENES}


# ---------------------------------------------------------------- one replicate
def analyse_replicate(args):
    """Score every scenario of one replicate for the given numbers of twin pairs (more than 6,000 stack a second replicate behind the first); returns the rows."""
    sim_dir, rep, n_twins = args
    rows = []
    for index, (name, kind, source) in enumerate(SCENARIOS):
        seed_index = DRIFT_SEED_INDEX if kind == "drift" else index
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
            stats = twin_stats(data["gene_1_mRNA"][chosen], data["gene_2_mRNA"][chosen], variance=VARIANCE, warn=False)
            rows.append(dict(scenario=name, rep=rep, N=n, **stats))
    return rows


def main(out_name="twin_covariance_decomposition_z_scores.csv"):
    """Score SCENARIOS (this module's list; the drift script replaces it) and write analysis_data/<out_name> (default --out)."""
    global VARIANCE, SOURCE
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "heterogeneity_vs_regulation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99", help="replicate range, e.g. 0-99 or 5")
    ap.add_argument("--n-twins", type=int, nargs="+", default=DEFAULT_N_TWINS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", out_name))
    ap.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--source", default="merged", choices=["merged", "replicates"],
                    help="merged = the 12,000-clone systems in <simulation-dir>/merged_12k (default)"
                         "replicates = the 6,000-clone files, replicate rep + 100 stacked for N = 12,000 (the earlier input)")
    a = ap.parse_args()
    VARIANCE = a.variance
    SOURCE = a.source
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    reps = list(range(int(lo), int(hi) + 1))
    if SOURCE == "merged":                                   # read every needed system once, before the workers start (fork shares SYSTEMS)
        archives = sorted({archive_name(kind, c) for _, kind, source in SCENARIOS for c in source})
        load_jobs = [(os.path.join(a.simulation_dir, MERGED_FOLDER, f"{name}.tar.gz"), set(reps)) for name in archives]
        with mp.Pool(min(a.jobs, len(load_jobs))) as pool:
            SYSTEMS.update(pool.map(load_merged_archive, load_jobs, chunksize=1))
        print(f"read {len(reps)} systems from each of {len(archives)} archives in {os.path.join(a.simulation_dir, MERGED_FOLDER)}")
    jobs = [(a.simulation_dir, rep, a.n_twins) for rep in reps]
    with mp.Pool(a.jobs) as pool:
        results = pool.map(analyse_replicate, jobs, chunksize=1)
    table = pd.DataFrame([row for rows in results for row in rows])
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows")


# %% Main
if __name__ == "__main__":
    main()
