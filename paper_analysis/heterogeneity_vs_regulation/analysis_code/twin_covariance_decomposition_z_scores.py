"""Twin covariance decomposition z-scores for the six heterogeneity_vs_regulation scenarios.
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Figure   : heterogeneity_vs_regulation (A,B vs A->B; single state, 2 states, drift).
Used for : z_rho / z_rho_s / z_rho_Delta box plots with 6,000 twin pairs, and the effect of the number of twin pairs
           (see plot_code/plot_z_scores_6000_twins.py and, since 2026-11-29, extended_figures/size_effect/plot_code/plot_n_twins_effect.py).

Input    : [2026-11-29] default (--source merged): the 12,000-clone systems simulation_data/merged_12k/<config>.tar.gz and drift_<network>.tar.gz
           (system k = replicate k + replicate k + 100, made by paper_analysis/merge_simulations_12k.py); gives exactly the same table as below.
           --source replicates: the raw simulations (symlinked in final_figure_data/heterogeneity_vs_regulation/simulation_data/):
             single_and_two_state_simulations/<config>/df_rows_*_ncells_6000_<config>_rep_<n>_<id>.csv   (single state, low/high k_on)
             drift_lowhigh_Kramp/<network>/df_*_ncells_6000_<network>_drift_lowhigh_Kramp_rep_<n>_<id>.csv   (drift)
           Only time_step == 20 h is used (columns time_step, clone_id, replicate, gene_1_mRNA, gene_2_mRNA).
           clone_id = twin pair, replicate (1, 2) = the two sisters.
Output   : analysis_data/twin_covariance_decomposition_z_scores.csv, one row per scenario x replicate x number of twin pairs (N).

[2026-11-29] This script scores the four plotted scenarios (single state and two states, A_B and A_to_B). The two drift scenarios are
           not in the Figure 2 plots and are scored separately by twin_covariance_decomposition_z_scores_drift.py
           (-> analysis_data/twin_covariance_decomposition_z_scores_drift.csv); the drift archives are no longer needed here.
[2026-12-01] twin_covariance_decomposition_z_scores_drift.py archived (_archive/fig2_drift_zscores_20261201/); the drift data and their
           analysis are in paper_analysis/extended_figures/drift_simulation and final_figure_data/extended_figures/drift_simulation.
           DRIFT_SCENARIOS and the legacy --source drift paths below are no longer used.
Scenarios (rep = 0..99 by default)
  A_B (single state)     figure_2 A_B                      A_to_B (single state)   figure_2 A_to_B
  A_B (two states)       3,000 twins from A_B_low_k_on + 3,000 from A_B_high_k_on (random clones, same replicate number)
  A_to_B (two states)    same with A_to_B_low_k_on / A_to_B_high_k_on
  A_B (drift)            drift_lowhigh_Kramp/A_B           A_to_B (drift)          drift_lowhigh_Kramp/A_to_B
For each scenario and replicate the 6,000 twin pairs are put in one fixed random order and the first N are used,
so the designs with fewer twin pairs are subsets of the larger ones.
[2026-11-17] N = 12,000: the 6,000 twin pairs of replicate rep + 100 (an independent simulation of the same configuration; two states: its own
3,000 low + 3,000 high k_on twins) are stacked behind those of replicate rep, so N = 12,000 contains the N = 6,000 set; N <= 6,000 are unchanged.

Statistics (computed by twinfer.inference.covariance_decomposition_z_scores.twin_stats, where they are defined in detail)
  S            Spearman correlation between the two genes over all cells (both sisters)
  rho_s        cross-sister part: correlation of gene X in sister 1 with gene Y in sister 2 (and vice versa)   -> shared part
  U            S - rho_s                                                                                         -> unshared part
  h_x, h_y     sister correlation of each gene (how similar the two sisters are), clipped at 0 where used for the null
  sigma_rho    null standard deviation of S,  sqrt((0.5 + 0.5 h_x h_y) / N)
  z_rho        S / sigma_rho
  z_rho_s      sign(S) * rho_s / sqrt((1 + S^2 + h_x h_y) / (2N))                 (shared-part z-score, z_rho_s)
  z_rho_Delta  r_delta * sqrt(N), r_delta = correlation of the sister differences of the two genes   (unshared-part z-score)
  A_s, A_u     rho_s / sigma_rho and U / sigma_rho (z_rho = A_s + A_u)
  c            sqrt((1 - h_x)(1 - h_y)) * (1 / sqrt(N)) / sigma_rho  (A_u = c * z_rho_Delta)

[2026-11-18; removed 2026-12-03] --variance sandwich (default until 2026-11-22): the standard deviations of z_rho, z_rho_s, z_rho_Delta are the sandwich variances of the twinfer package
           (estimated from the twin pairs; see the package header); the columns sigma_rho_s, sigma_D and low_expression (a gene expressed in < 5% of the
           cells: the sandwich is unreliable there) are added. --variance package gives the earlier formulas.
Requires : numpy, pandas (the twinfer-code environment). Runtime: about 35 s for 100 replicates with 4 processes.
Usage    : python twin_covariance_decomposition_z_scores.py [--reps 0-99] [--n-twins 250 500 1000 3000 6000] [--jobs 8]
                                                          [--simulation-dir DIR] [--out CSV]
           (defaults: final_figure_data/heterogeneity_vs_regulation/{simulation_data, analysis_data}, N = 250 500 1000 1500 2000 2500 3000 6000)
"""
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

N_CLONES = 6000                 # twin pairs per simulation
TIME_STEP = 20                  # hours after division used for the analysis
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
# DEFAULT_N_TWINS = [250, 500, 1000, 1500, 2000, 2500, 3000, 6000]   # [2026-11-17 replaced: + 12000]
DEFAULT_N_TWINS = [250, 500, 1000, 1500, 2000, 2500, 3000, 6000, 12000]
# VARIANCE = "sandwich"               # [2026-11-18] variance of the z-scores (--variance; "package" = the earlier formulas); set in main(), inherited by the workers   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
VARIANCE = "exact"                  # [2026-11-22] variance of the z-scores (--variance: exact / package; [2026-12-03] sandwich removed); set in main(), inherited by the workers
SECOND_REP_OFFSET = 100         # [2026-11-17] N = 12000: replicate rep + 100 is stacked behind replicate rep (reps 0-99 use 100-199)

# scenario name -> (kind, source). Index in this list is part of the random seeds (drift scenarios use 7).
SCENARIOS = [
    ("A_B (single state)",   "single", ["A_B"]),
    ("A_to_B (single state)", "single", ["A_to_B"]),
    ("A_B (two states)",     "two_state", ["A_B_low_k_on", "A_B_high_k_on"]),
    ("A_to_B (two states)",  "two_state", ["A_to_B_low_k_on", "A_to_B_high_k_on"]),
    # [2026-11-29 moved: the drift scenarios are not in the Figure 2 plots; twin_covariance_decomposition_z_scores_drift.py scores them
    #  into their own table. The seeds of the four scenarios above (their index here) are unchanged.]
    # ("A_B (drift)",          "drift", ["A_B"]),
    # ("A_to_B (drift)",       "drift", ["A_to_B"]),
]
DRIFT_SCENARIOS = [                 # [2026-11-29] used by twin_covariance_decomposition_z_scores_drift.py (seed index DRIFT_SEED_INDEX)
    ("A_B (drift)",          "drift", ["A_B"]),
    ("A_to_B (drift)",       "drift", ["A_to_B"]),
]
DRIFT_SEED_INDEX = 7


# ---------------------------------------------------------------- reading the simulations
def read_sisters(path):
    """-> {gene: (N_CLONES, 2) array of mRNA counts at TIME_STEP}, rows ordered by clone_id, columns = sister 1, 2."""
    table = pd.read_csv(path, usecols=["time_step", "gene_1_mRNA", "gene_2_mRNA", "replicate", "clone_id"])
    return sister_arrays(table, GENES, TIME_STEP)[1]


# [2026-11-29] The 12,000-clone systems (simulation_data/merged_12k/<config>.tar.gz, made by paper_analysis/merge_simulations_12k.py) are the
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
    files = glob.glob(os.path.join(sim_dir, "drift_lowhigh_Kramp", network,
                                   f"df_*_ncells_{N_CLONES}_{network}_drift_lowhigh_Kramp_rep_{rep}_*.csv"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one drift file for {network} replicate {rep}, found {len(files)}")
    return files[0]


def scenario_data(sim_dir, kind, source, rep, seed_index):
    """The 6,000 twin pairs of one scenario and replicate, as {gene: (6000, 2)}."""
    if SOURCE == "merged":                                   # [2026-11-29] same replicate, read from the 12,000-clone systems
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
    sim_dir, rep, n_twins = args
    rows = []
    for index, (name, kind, source) in enumerate(SCENARIOS):
        seed_index = DRIFT_SEED_INDEX if kind == "drift" else index
        data = scenario_data(sim_dir, kind, source, rep, seed_index)
        order = np.random.RandomState(rep * 100 + seed_index + 12345).permutation(N_CLONES)
        if max(n_twins) > N_CLONES:                   # [2026-11-17] more than 6,000 twin pairs: replicate rep + SECOND_REP_OFFSET (an independent
            second_rep = rep + SECOND_REP_OFFSET      # simulation of the same configuration) is stacked behind; N <= 6000 stay subsets of rep alone
            second = scenario_data(sim_dir, kind, source, second_rep, seed_index)
            data = {g: np.vstack([data[g], second[g]]) for g in GENES}
            order = np.concatenate([order, N_CLONES + np.random.RandomState(second_rep * 100 + seed_index + 12345).permutation(N_CLONES)])
        for n in n_twins:
            assert n <= len(order), f"N = {n} is more than the {len(order)} twin pairs available"
            chosen = order[:n]
            # stats = twin_stats(data["gene_1_mRNA"][chosen], data["gene_2_mRNA"][chosen])   # [2026-11-18 replaced: --variance (default sandwich)]
            stats = twin_stats(data["gene_1_mRNA"][chosen], data["gene_2_mRNA"][chosen], variance=VARIANCE, warn=False)
            rows.append(dict(scenario=name, rep=rep, N=n, **stats))
    return rows


# if __name__ == "__main__":   # [2026-11-29 replaced: the run is main(), shared with twin_covariance_decomposition_z_scores_drift.py]
def main(out_name="twin_covariance_decomposition_z_scores.csv"):
    """Score SCENARIOS (this module's list; the drift script replaces it) and write analysis_data/<out_name> (default --out)."""
    global VARIANCE, SOURCE
    project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    figure_data = os.path.join(project, "final_figure_data", "heterogeneity_vs_regulation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99", help="replicate range, e.g. 0-99 or 5")
    ap.add_argument("--n-twins", type=int, nargs="+", default=DEFAULT_N_TWINS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    # ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", "twin_covariance_decomposition_z_scores.csv"))   # [2026-11-29: out_name]
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", out_name))
    # ap.add_argument("--variance", default="sandwich", choices=["sandwich", "package"], help="[2026-11-18] standard deviations of the z-scores (twinfer variance option)")   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # ap.add_argument("--variance", default="exact", choices=["exact", "sandwich", "package"], help=...)      [2026-12-03 replaced: sandwich removed]
    ap.add_argument("--variance", default="exact", choices=["exact", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--source", default="merged", choices=["merged", "replicates"],
                    help="[2026-11-29] merged = the 12,000-clone systems in <simulation-dir>/merged_12k (default); "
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


if __name__ == "__main__":
    main()
