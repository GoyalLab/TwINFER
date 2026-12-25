"""Twin cross-correlation for every pair of measurement times (t1 < t2) of the causal_direction_inference repression and activation systems
(extended figure: effect_time_cross_correlation).

Figure   : extended_figures / effect_time_cross_correlation (triangle heatmaps, plot_code/plot_cross_correlation_time_pairs.py).
           Remake of the old extended-figure panel "Cross-correlation for sampling at different t1 and t2" (old code:
           _archive/nonfinal_code_20261129/paper_analysis/extended_figures/analysis.ipynb cells 26-28, plot.ipynb cells 17-18), on the final data.
Data     : Figure 2 (causal_direction_inference) 12,000-clone systems, final_figure_data/causal_direction_inference/simulation_data/merged_12k/
           <scenario>.tar.gz: A_rep_B (repression, x -| y) and A_to_B (activation, x -> y), system `system` of the settings; all time points
           0-48 h. x = gene_1_mRNA, y = gene_2_mRNA.
Design   : the cross group of the package (sample_cells_once, split 1 : 1 : 2, seed 101010 + system): 6000 clones, one sister (chosen at random by
           the package) measured at t1 and the other at t2 - the cross clones of the causal_direction_inference analysis. For every t1 < t2:
             rho_dag_xy = Spearman(x at t1, y at t2), rho_dag_yx = Spearman(y at t1, x at t2) over the cross clones,
             z = rho_dag * sqrt(N_cross - 1) (the package's exact re-pairing SD), p = two-sided normal p-value.
           Old version: one 6000-clone replicate, 3000 cross clones with sister 1 always at t1, significance from 10,000 shuffles per cell;
           here the analytical null (it matches the shuffles: extended_figures/null_distribution_plots).
Check    : the value at (t1, t2) = (1, 20) must equal the shipped causal_direction_inference table (rho_dag_xy, rho_dag_yx of this system); stops otherwise.
Inputs   : analysis_code/cross_correlation_time_pairs_settings.json (scenarios, system).
Output   : final_figure_data/extended_figures/effect_time_cross_correlation/analysis_data/cross_correlation_time_pairs.csv
           (scenario, system, t1, t2, N_cross, rho_dag_xy, rho_dag_yx, z_dag_xy, z_dag_yx, p_xy, p_yx)
Requires : numpy, pandas, scipy, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : ~1-2 min (reading one system per scenario, 1176 time pairs).
Usage    : python cross_correlation_time_pairs.py
"""
import io
import json
import os
import pathlib
import re
import tarfile

import numpy as np
import pandas as pd
from scipy.stats import norm

from twinfer.inference.covariance_decomposition_z_scores import average_rank
from twinfer.simulation.sample_cells import split_clones

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
FIG3_DIR = os.path.join(PROJECT, "final_figure_data", "causal_direction_inference")
ARCHIVES = os.path.join(FIG3_DIR, "simulation_data", "merged_12k")
FIG3_TABLE = os.path.join(FIG3_DIR, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv")
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "effect_time_cross_correlation", "analysis_data",
                   "cross_correlation_time_pairs.csv")
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
SPLIT = (1, 1, 2)                     # the final causal_direction_inference split
CHECK_TIMES = (1, 20)                 # the time points of the causal_direction_inference analysis
TOLERANCE = 1e-10


def spearman(u, v):
    """Spearman correlation (average ranks), as the package's cross-time correlation."""
    ru, rv = average_rank(u), average_rank(v)
    ru, rv = ru - ru.mean(), rv - rv.mean()
    return (ru * rv).sum() / np.sqrt((ru ** 2).sum() * (rv ** 2).sum())


def read_system(scenario, system):
    """Read one system (by number) of a scenario from its archive in one pass."""
    with tarfile.open(os.path.join(ARCHIVES, f"{scenario}.tar.gz"), "r|gz") as tar:
        for member in tar:
            match = re.search(r"system_(\d+)\.csv$", member.name)
            if match and int(match.group(1)) == system:
                return pd.read_csv(io.BytesIO(tar.extractfile(member).read()), usecols=["time_step", "clone_id", "replicate"] + GENES)
    raise SystemExit(f"{scenario}: system {system} not in the archive")


def scenario_rows(scenario, system, shipped):
    """Cross-time z-scores of every pair of time points of one system, using the package's cross group (same seeded split as causal_direction_inference); returns the rows, checked against the shipped table."""
    table = read_system(scenario, system)
    times = sorted(table.time_step.unique())
    by_time = {t: g.set_index(["clone_id", "replicate"]) for t, g in table.groupby("time_step")}
    # the package's cross group: the clones present at the two analysed times, split with the causal_direction_inference seed
    clones = sorted(set(by_time[CHECK_TIMES[0]].index.get_level_values(0)) & set(by_time[CHECK_TIMES[1]].index.get_level_values(0)))
    rng = np.random.RandomState(101010 + system)
    _, _, cross = split_clones(clones, SPLIT, rng)
    sister1 = rng.randint(1, 3, len(cross))
    first = {t: by_time[t].reindex(list(zip(cross, sister1)))[GENES].to_numpy(float) for t in times}          # the sister measured at t1
    second = {t: by_time[t].reindex(list(zip(cross, 3 - sister1)))[GENES].to_numpy(float) for t in times}    # the sister measured at t2
    n = len(cross)
    rows = []
    for i, t1 in enumerate(times):
        for t2 in times[i + 1:]:
            xy, yx = spearman(first[t1][:, 0], second[t2][:, 1]), spearman(first[t1][:, 1], second[t2][:, 0])
            z_xy, z_yx = xy * np.sqrt(n - 1), yx * np.sqrt(n - 1)
            rows.append(dict(scenario=scenario, system=system, t1=t1, t2=t2, N_cross=n, rho_dag_xy=xy, rho_dag_yx=yx, z_dag_xy=z_xy, z_dag_yx=z_yx,
                             p_xy=2 * norm.sf(abs(z_xy)), p_yx=2 * norm.sf(abs(z_yx))))
    check = next(r for r in rows if (r["t1"], r["t2"]) == CHECK_TIMES)
    for c in ("rho_dag_xy", "rho_dag_yx"):
        if not abs(check[c] - shipped[c]) <= TOLERANCE:
            raise SystemExit(f"check failed: {scenario} system {system} {c} at {CHECK_TIMES}: {check[c]} vs shipped {shipped[c]}")
    print(f"{scenario} system {system}: {len(rows)} time pairs, N_cross = {n}; (1 h, 20 h) = shipped causal_direction_inference table", flush=True)
    return rows


if __name__ == "__main__":
    settings = json.loads((HERE / "cross_correlation_time_pairs_settings.json").read_text())
    fig3 = pd.read_csv(FIG3_TABLE)
    rows = []
    for scenario in settings["scenarios"]:
        shipped = fig3[(fig3.scenario == scenario) & (fig3.rep == settings["system"])].iloc[0]
        rows += scenario_rows(scenario, settings["system"], shipped)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(rows)} rows")
