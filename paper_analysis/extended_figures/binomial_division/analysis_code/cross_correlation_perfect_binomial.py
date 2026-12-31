"""Twin cross-correlation of the four heterogeneity_vs_regulation scenarios with perfect (identical) and binomial division (extended figure: binomial_division).

Figure   : extended_figures / binomial_division (plot_code/plot_binomial_division.py). The three twin z-scores of the same replicates come from the
           final heterogeneity_vs_regulation analysis (heterogeneity_vs_regulation/analysis_code/twin_coexpression_decomposition_z_scores.py): perfect = the stored
           table, binomial = the same script run with --simulation-dir .../simulation_data_binomial (see the README of this figure).
Data     : 12,000-clone replicates 0-99, all time points; x = gene_1_mRNA, y = gene_2_mRNA.
             perfect  final_figure_data/heterogeneity_vs_regulation/simulation_data/<config>.tar.gz          (sisters identical at division)
             binomial final_figure_data/heterogeneity_vs_regulation/simulation_data_binomial/<config>.tar.gz (every molecule split
                      binomially between the sisters, p = 0.5)
           Scenarios (heterogeneity_vs_regulation order = inference scenarios 1-4): X_Y (single state), X_to_Y (single state), X_to_Y (two states), X_Y (two states).
           Two states: a 12,000-clone replicate made of 6,000 clones of the low-k_on replicate k and 6,000 of the high-k_on replicate k (random clones,
           numpy RandomState(10 k + scenario index), the same seeding rule as the heterogeneity_vs_regulation twin mixing; high clone ids + 12,000).
Design   : the package's split of a two-time-point table (sample_cells_once, 1 : 1 : 2, seed 101010 + replicate), t1 = 1 h, t2 = 20 h (causal_direction_inference):
           6,000 cross clones, one sister at t1 (chosen at random by the package) and the other at t2.
             rho_dag_xy = Spearman(x at t1, y at t2), rho_dag_yx = Spearman(y at t1, x at t2); z = rho_dag sqrt(N_cross - 1) (exact re-pairing SD).
Check    : for replicate 0 of every division and scenario, infer_with_twinfer on the same table gives the same rho_dag_xy / rho_dag_yx (stops otherwise).
Inputs   : analysis_code/cross_correlation_perfect_binomial_settings.json (replicates, processes).
Output   : final_figure_data/extended_figures/binomial_division/analysis_data/cross_correlation_perfect_binomial.csv
           (division, scenario, replicate, N_cross, rho_dag_xy, rho_dag_yx, z_rho_dag_xy, z_rho_dag_yx)
Requires : numpy, pandas, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : reading the archives dominates (~15-30 min with 3 processes; one replicate per archive in memory at a time).
Usage    : python3 cross_correlation_perfect_binomial.py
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
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once, split_clones

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
HETEROGENEITY = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation")
SOURCES = {"perfect": os.path.join(HETEROGENEITY, "simulation_data"), "binomial": os.path.join(HETEROGENEITY, "simulation_data_binomial")}
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "binomial_division", "analysis_data", "cross_correlation_perfect_binomial.csv")
# scenario -> archives (one = single state; low, high = two states); index = the heterogeneity_vs_regulation seed index
SCENARIOS = {"X_Y (single state)": ["X_Y"], "X_to_Y (single state)": ["X_to_Y"],
             "X_Y (two states)": ["X_Y_low_k_on", "X_Y_high_k_on"], "X_to_Y (two states)": ["X_to_Y_low_k_on", "X_to_Y_high_k_on"]}
HETEROGENEITY_INDEX = {"X_Y (single state)": 0, "X_to_Y (single state)": 1, "X_Y (two states)": 2, "X_to_Y (two states)": 3}   # heterogeneity_vs_regulation SCENARIOS order
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
COLUMNS = ["time_step", "clone_id", "replicate"] + GENES
T1, T2 = 1, 20
SPLIT = (1, 1, 2)
N_CLONES = 12000
TOLERANCE = 1e-10


def spearman(u, v):
    """Spearman correlation of ``u`` and ``v`` (Pearson correlation of their average ranks)."""
    ru, rv = average_rank(u), average_rank(v)
    ru, rv = ru - ru.mean(), rv - rv.mean()
    return (ru * rv).sum() / np.sqrt((ru ** 2).sum() * (rv ** 2).sum())


def replicates_of(path, wanted):
    """Yield (replicate, table at T1 and T2) in archive order, one member in memory at a time."""
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            table = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), usecols=COLUMNS)
            yield int(match.group(1)), table[table.time_step.isin([T1, T2])].reset_index(drop=True)


def two_state_table(low, high, k, index):
    """6,000 random clones of the low-k_on replicate + 6,000 of the high-k_on replicate (high clone ids + N_CLONES)."""
    rng = np.random.RandomState(10 * k + index)
    pick_low = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    pick_high = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
    high = high[high.clone_id.isin(pick_high)].copy()
    high["clone_id"] += N_CLONES
    return pd.concat([low[low.clone_id.isin(pick_low)], high], ignore_index=True)


def cross_correlations(table, replicate):
    """rho_dag of the package's cross group (same rng calls as sample_cells_once)."""
    a = table[table.time_step == T1].set_index(["clone_id", "replicate"])
    b = table[table.time_step == T2].set_index(["clone_id", "replicate"])
    clones = sorted(set(a.index.get_level_values(0)) & set(b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + replicate)
    _, _, cross = split_clones(clones, SPLIT, rng)
    sister1 = rng.randint(1, 3, len(cross))
    at1 = a.reindex(list(zip(cross, sister1)))[GENES].to_numpy(float)
    at2 = b.reindex(list(zip(cross, 3 - sister1)))[GENES].to_numpy(float)
    return len(cross), spearman(at1[:, 0], at2[:, 1]), spearman(at1[:, 1], at2[:, 0])


def job(args):
    """Score one (division, scenario) pair: for every wanted replicate, the twin cross-correlations x(t1)-y(t2) and y(t1)-x(t2) from the archives of the scenario; the first replicate is checked against ``infer_with_twinfer`` within TOLERANCE. Returns the rows of the table."""
    division, scenario, wanted = args
    archives = [os.path.join(SOURCES[division], f"{name}.tar.gz") for name in SCENARIOS[scenario]]
    streams = [replicates_of(path, wanted) for path in archives]
    rows = []
    for parts in zip(*streams):                                    # the same replicate of each archive (archives are in replicate order)
        ks = {k for k, _ in parts}
        if len(ks) != 1:
            raise SystemExit(f"{division} {scenario}: archives out of step {ks}")
        k = ks.pop()
        table = parts[0][1] if len(parts) == 1 else two_state_table(parts[0][1], parts[1][1], k, HETEROGENEITY_INDEX[scenario])
        n, xy, yx = cross_correlations(table, k)
        if k == min(wanted):                                       # check against the package
            cells = sample_cells_once(table, [T1, T2], split=SPLIT, seed=101010 + k)              # every cell measured once
            ref = infer_with_twinfer(cells, GENES, time_points=[T1, T2], seed=101010 + k, correction="none").iloc[0]
            if not (abs(ref.rho_dag_xy - xy) <= TOLERANCE and abs(ref.rho_dag_yx - yx) <= TOLERANCE):
                raise SystemExit(f"check failed: {division} {scenario} replicate {k}")
        rows.append(dict(division=division, scenario=scenario, replicate=k, N_cross=n, rho_dag_xy=xy, rho_dag_yx=yx,
                         z_rho_dag_xy=xy * np.sqrt(n - 1), z_rho_dag_yx=yx * np.sqrt(n - 1)))
    if {r["replicate"] for r in rows} != wanted:
        raise SystemExit(f"{division} {scenario}: replicates missing")
    print(f"{division} {scenario}: {len(rows)} replicates (replicate {min(wanted)} = infer_with_twinfer)", flush=True)
    return rows


if __name__ == "__main__":
    settings = json.loads((HERE / "cross_correlation_perfect_binomial_settings.json").read_text())
    wanted = set(range(settings["replicates"][0], settings["replicates"][1] + 1))
    jobs = [(d, s, wanted) for d in SOURCES for s in SCENARIOS]
    with mp.Pool(settings["processes"]) as pool:
        results = pool.map(job, jobs, chunksize=1)
    table = pd.DataFrame([r for rows in results for r in rows])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    summary = table.groupby(["scenario", "division"], sort=False)[["z_rho_dag_xy", "z_rho_dag_yx"]].median()
    print(summary.round(2).to_string())
    print(f"wrote {OUT}: {len(table)} rows")
