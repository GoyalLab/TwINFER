"""Effect of the number of clones on the twin cross-correlation of the causal_direction_inference scenarios (extended figure: size effect).

Figure   : extended_figures / size_effect (companion of plot_code/plot_n_twins_effect.py, which shows the same for the heterogeneity_vs_regulation twin statistics).
Data     : the Figure 2 (causal_direction_inference) 12,000-clone replicates, final_figure_data/causal_direction_inference/simulation_data/
           <scenario>.tar.gz, replicates 0-99 of the six scenarios (X_Y, X_to_Y, X_rep_Y, X_and_Y_both_repress, X_rep_Y_Y_to_X, X_and_Y), time
           points 1 h and 20 h. Gene X = gene_1_mRNA, gene Y = gene_2_mRNA.
Design   : only the twin cross-correlation is computed, so every clone can be a cross clone (one sister measured at t1 = 1 h, the other at t2 = 20 h).
           For each scenario and replicate the 12,000 clones get one fixed random order (seed 101010 + replicate) and one fixed random choice of the
           sister measured at t1; the cross group of size N is the first N clones of that order, so every smaller N is a subset of the larger
           ones (as the twin pairs of the heterogeneity_vs_regulation size effect). N = 250, 500, 1000, 3000, 6000, 12000 (the numbers of the heterogeneity_vs_regulation plot).
Statistics (Spearman, average ranks, as the package):
           rho_dag_xy = corr(X at t1, Y at t2), rho_dag_yx = corr(Y at t1, X at t2) over the N cross clones;
           z_rho_dag = rho_dag / sigma_rho_dag, sigma_rho_dag = 1 / sqrt(N - 1) (the package's exact re-pairing SD for ranks).
Check    : for every replicate the cross group of the package's own split (sample_cells_once: 1 : 1 : 2, seed 101010 + replicate, 6000 cross clones) is
           rebuilt and its rho_dag_xy / rho_dag_yx are compared with the stored causal_direction_inference table
           (final_figure_data/causal_direction_inference/analysis_data/twin_cross_correlation_z_scores.csv);
           the script stops if a difference exceeds 1e-10.
Inputs   : analysis_code/cross_correlation_n_clones_settings.json (replicates, N values, processes).
Output   : final_figure_data/extended_figures/size_effect/analysis_data/cross_correlation_n_clones.csv
           (scenario, replicate, N, rho_dag_xy, rho_dag_yx, sigma_rho_dag, z_rho_dag_xy, z_rho_dag_yx)
Requires : numpy, pandas, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : reading the six archives dominates (~5-10 min with 3 processes, one archive per process at a time); little memory (one replicate at a time).
Usage    : python3 cross_correlation_n_clones.py
"""
import io
import json
import multiprocessing as mp
import os
import pathlib
import re
import tarfile

import numpy as np
import pandas as pd

from twinfer.inference.analytical_z_scores import average_rank
from twinfer.simulation.sample_cells import split_clones

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
CAUSAL_DIRECTION_DIR = os.path.join(PROJECT, "final_figure_data", "causal_direction_inference")
ARCHIVES = os.path.join(CAUSAL_DIRECTION_DIR, "simulation_data")
CAUSAL_DIRECTION_TABLE = os.path.join(CAUSAL_DIRECTION_DIR, "analysis_data", "twin_cross_correlation_z_scores.csv")
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "size_effect", "analysis_data", "cross_correlation_n_clones.csv")
SCENARIOS = ["X_Y", "X_to_Y", "X_rep_Y", "X_and_Y_both_repress", "X_rep_Y_Y_to_X", "X_and_Y"]   # causal_direction_inference order
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
T1, T2 = 1, 20
SPLIT = (1, 1, 2)                                                        # the package's split of the final causal_direction_inference run (for the check)
TOLERANCE = 1e-10


def spearman(u, v):
    """Spearman correlation (average ranks), as the package's twin cross-correlation."""
    ru, rv = average_rank(u), average_rank(v)
    ru, rv = ru - ru.mean(), rv - rv.mean()
    return (ru * rv).sum() / np.sqrt((ru ** 2).sum() * (rv ** 2).sum())


def cross_values(at1, at2, clones, sister1):
    """X, Y of the given clones: the sister1 cell at t1 and the other sister at t2 (at1, at2 indexed by (clone, sister))."""
    a = at1.reindex(list(zip(clones, sister1)))[GENES].to_numpy(float)
    b = at2.reindex(list(zip(clones, 3 - sister1)))[GENES].to_numpy(float)
    return a, b


def one_replicate(scenario, p, table, n_values, stored):
    """Twin cross-correlation z-scores of one replicate for every number of clones N in ``n_values``: first N clones of a fixed clone order and sister choice; first checks that the package's cross group reproduces the stored causal_direction_inference values."""
    at1 = table[table.time_step == T1].set_index(["clone_id", "replicate"])
    at2 = table[table.time_step == T2].set_index(["clone_id", "replicate"])
    clones = sorted(set(at1.index.get_level_values(0)) & set(at2.index.get_level_values(0)))
    # check: the package's own cross group reproduces the stored causal_direction_inference values
    rng = np.random.RandomState(101010 + p)
    _, _, cross = split_clones(clones, SPLIT, rng)
    a, b = cross_values(at1, at2, cross, rng.randint(1, 3, len(cross)))
    for name, value in (("rho_dag_xy", spearman(a[:, 0], b[:, 1])), ("rho_dag_yx", spearman(a[:, 1], b[:, 0]))):
        if not abs(value - stored[name]) <= TOLERANCE:
            raise SystemExit(f"check failed: {scenario} replicate {p} {name} {value} vs stored {stored[name]}")
    # size effect: fixed clone order and sister choice, first N clones
    rng = np.random.RandomState(101010 + p)
    order = rng.permutation(np.asarray(clones))
    sister1 = rng.randint(1, 3, len(order))
    a, b = cross_values(at1, at2, order, sister1)
    rows = []
    for n in n_values:
        if n > len(order):
            raise SystemExit(f"{scenario} replicate {p}: N = {n} > {len(order)} clones")
        sigma = 1 / np.sqrt(n - 1)
        xy, yx = spearman(a[:n, 0], b[:n, 1]), spearman(a[:n, 1], b[:n, 0])
        rows.append(dict(scenario=scenario, replicate=p, N=n, rho_dag_xy=xy, rho_dag_yx=yx, sigma_rho_dag=sigma, z_rho_dag_xy=xy / sigma, z_rho_dag_yx=yx / sigma))
    return rows


def scenario_job(job):
    """Stream one archive (one replicate in memory at a time) and score the wanted replicates."""
    scenario, replicates, n_values = job
    stored = pd.read_csv(CAUSAL_DIRECTION_TABLE)
    stored = stored[stored.scenario == scenario].set_index("replicate")
    rows, done = [], set()
    with tarfile.open(os.path.join(ARCHIVES, f"{scenario}.tar.gz"), "r|gz") as tar:
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in replicates:
                continue
            p = int(match.group(1))
            table = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), usecols=["time_step", "clone_id", "replicate"] + GENES)
            table = table[table.time_step.isin([T1, T2])]
            rows += one_replicate(scenario, p, table, n_values, stored.loc[p])
            done.add(p)
            if done == replicates:
                break
    missing = sorted(replicates - done)
    if missing:
        raise SystemExit(f"{scenario}: replicates {missing[:5]} not in the archive")
    print(f"{scenario}: {len(done)} replicates, package cross group = stored causal_direction_inference table (|diff| <= {TOLERANCE:g})", flush=True)
    return rows


if __name__ == "__main__":
    settings = json.loads((HERE / "cross_correlation_n_clones_settings.json").read_text())
    replicates = set(range(settings["replicates"][0], settings["replicates"][1] + 1))
    with mp.Pool(settings["processes"]) as pool:
        results = pool.map(scenario_job, [(s, replicates, settings["n_clones"]) for s in SCENARIOS], chunksize=1)
    table = pd.DataFrame([row for rows in results for row in rows])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    summary = table.groupby(["scenario", "N"], sort=False).agg(median_z_xy=("z_rho_dag_xy", "median"), median_z_yx=("z_rho_dag_yx", "median"),
                                                               frac_xy=("z_rho_dag_xy", lambda z: (z.abs() > 1.96).mean()),
                                                               frac_yx=("z_rho_dag_yx", lambda z: (z.abs() > 1.96).mean()))
    with pd.option_context("display.width", 200):
        print(summary.round(2).to_string())
    print(f"wrote {OUT}: {len(table)} rows")
