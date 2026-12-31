"""Twin correlations rho, rho_s and rho_Delta at every measurement time after division (extended figure: effect_time_twin_correlation).

Figure   : extended_figures / effect_time_twin_correlation (plot_code/plot_twin_correlations_over_time.py).
Data     : the Figure 2 (heterogeneity_vs_regulation) simulations, final_figure_data/heterogeneity_vs_regulation/simulation_data/
           <config>.tar.gz, all time points 0-48 h. Scenarios: X_Y (single state) = X, Y; X_to_Y (single state) = X -> Y; X_Y (two states) = X, Y with
           two states (3000 clones of the low-k_on and 3000 of the high-k_on simulation). x = gene_1_mRNA, y = gene_2_mRNA.
Cells    : exactly those of the heterogeneity_vs_regulation analysis (twin_coexpression_decomposition_z_scores.py): replicate k = the first 6000 clones of simulation k,
           two-state mixing with numpy RandomState(10 replicate + scenario index), the first n_twins twin pairs of the fixed order
           RandomState(100 replicate + scenario index + 12345); the same twin pairs at every time point.
Statistics: twinfer twin_stats (variance "exact", as heterogeneity_vs_regulation): rho = S (Spearman over all twin cells), rho_s (twin-shared), rho_Delta (rho_Delta,
           twin-difference) and their z-scores, at every time point.
Check    : at 20 h the values must equal the stored heterogeneity_vs_regulation table (final_figure_data/heterogeneity_vs_regulation/analysis_data/
           twin_coexpression_decomposition_z_scores.csv, N = n_twins); the script stops otherwise.
Inputs   : analysis_code/twin_correlations_over_time_settings.json (replicates, n_twins, processes).
Output   : final_figure_data/extended_figures/effect_time_twin_correlation/analysis_data/twin_correlations_over_time.csv
           (scenario, replicate, time_step, N, rho, rho_s, rho_Delta, z_rho, z_rho_s, z_rho_Delta)
Requires : numpy, pandas, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : reading the four archives dominates (~10-15 min with 3 processes, one replicate in memory at a time).
Usage    : python3 twin_correlations_over_time.py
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

from twinfer.inference.analytical_z_scores import twin_stats
from twinfer.inference.coexpression_decomposition_z_scores import sister_arrays

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
HETEROGENEITY = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation")
ARCHIVES = os.path.join(HETEROGENEITY, "simulation_data")
HETEROGENEITY_TABLE = os.path.join(HETEROGENEITY, "analysis_data", "twin_coexpression_decomposition_z_scores.csv")
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "effect_time_twin_correlation", "analysis_data", "twin_correlations_over_time.csv")
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
N_CLONES = 6000                                                      # the first half of the 12,000 clones of a replicate
CHECK_TIME = 20
# scenario -> (archives, heterogeneity_vs_regulation seed index = position in twin_coexpression_decomposition_z_scores.SCENARIOS)
SCENARIOS = {"X_Y (single state)": (["X_Y"], 0), "X_to_Y (single state)": (["X_to_Y"], 1), "X_Y (two states)": (["X_Y_low_k_on", "X_Y_high_k_on"], 2)}
COLUMNS = ["rho", "rho_s", "rho_Delta", "z_rho", "z_rho_s", "z_rho_Delta"]


def replicates_of(path, wanted):
    """Yield (replicate, {time: {gene: (6000, 2)}}) in archive order: the first 6000 clones, every time point."""
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            table = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), usecols=["time_step", "clone_id", "replicate"] + GENES)
            table = table[table.clone_id < N_CLONES]
            yield int(match.group(1)), {t: sister_arrays(table, GENES, t)[1] for t in sorted(table.time_step.unique())}


def job(args):
    """Score one scenario: for every wanted replicate, the twin statistics at every time point from the archives (two-state scenarios mix the low-k_on and high-k_on replicates as in heterogeneity_vs_regulation); returns the rows."""
    scenario, wanted, n_twins = args
    archives, index = SCENARIOS[scenario]
    rows = []
    for parts in zip(*[replicates_of(os.path.join(ARCHIVES, f"{a}.tar.gz"), wanted) for a in archives]):
        replicates = {k for k, _ in parts}
        if len(replicates) != 1:
            raise SystemExit(f"{scenario}: archives out of step {replicates}")
        replicate = replicates.pop()
        if len(parts) == 2:                                         # two states: the heterogeneity_vs_regulation mixing (same picks at every time point)
            rng = np.random.RandomState(replicate * 10 + index)
            pick_low = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
            pick_high = rng.choice(N_CLONES, N_CLONES // 2, replace=False)
            data = {t: {g: np.vstack([parts[0][1][t][g][pick_low], parts[1][1][t][g][pick_high]]) for g in GENES} for t in parts[0][1]}
        else:
            data = parts[0][1]
        chosen = np.random.RandomState(replicate * 100 + index + 12345).permutation(N_CLONES)[:n_twins]
        for t, d in data.items():
            stats = twin_stats(d[GENES[0]][chosen], d[GENES[1]][chosen], variance="exact")
            rows.append(dict(scenario=scenario, replicate=replicate, time_step=t, N=n_twins, **{c: stats[c] for c in COLUMNS}))
    print(f"{scenario}: {len({r['replicate'] for r in rows})} replicates x {len(data)} time points", flush=True)
    return rows


if __name__ == "__main__":
    settings = json.loads((HERE / "twin_correlations_over_time_settings.json").read_text())
    wanted = set(range(settings["replicates"][0], settings["replicates"][1] + 1))
    with mp.Pool(settings["processes"]) as pool:
        results = pool.map(job, [(s, wanted, settings["n_twins"]) for s in SCENARIOS], chunksize=1)
    table = pd.DataFrame([r for rows in results for r in rows])
    # check: 20 h = the stored heterogeneity_vs_regulation table
    heterogeneity = pd.read_csv(HETEROGENEITY_TABLE).rename(columns={"S": "rho", "r_delta": "rho_Delta"})   # also reads tables with the column names S and r_delta
    at = table[table.time_step == CHECK_TIME].merge(heterogeneity[heterogeneity.N == settings["n_twins"]], on=["scenario", "replicate"], suffixes=("", "_heterogeneity"))
    if len(at) != len(wanted) * len(SCENARIOS):
        raise SystemExit(f"check: {len(at)} rows matched the heterogeneity_vs_regulation table, expected {len(wanted) * len(SCENARIOS)}")
    worst = max(float(np.max(np.abs(at[c] - at[f"{c}_heterogeneity"]))) for c in COLUMNS)
    if not worst < 1e-9:
        raise SystemExit(f"check failed: the 20 h values differ from the heterogeneity_vs_regulation table by up to {worst:.2e}")
    print(f"check: 20 h = the stored heterogeneity_vs_regulation table ({len(at)} rows, max |difference| {worst:.1e})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.groupby(["scenario", "time_step"])[["rho", "rho_s", "rho_Delta"]].median().unstack(0).iloc[[0, 1, 2, 5, 10, 20, 30, 48]].round(3).to_string())
    print(f"wrote {OUT}: {len(table)} rows")
