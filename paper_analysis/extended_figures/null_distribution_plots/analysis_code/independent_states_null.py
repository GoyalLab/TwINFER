"""Calibration of z_rho_s on a true null: independent heritable states for X and Y, plus an optional non-inherited per-cell factor.

Figure   : extended_figures / null_distribution_plots (calibration of z_rho_s; table only).
Purpose  : z_rho_s = sign(rho-hat) rho_s / sigma_rho_s with sigma_rho_s^2 = (1 + rho-hat^2 + h_x h_y) / (2N) assumes a null in which there is no
           cross-sister X-Y link (rho_s = 0) while the within-cell correlation rho-hat and each gene's sister correlation h_x, h_y are kept.
           No permutation of one data set keeps rho-hat and h together, so this script builds many independent data sets in which rho_s = 0
           holds by construction and h_x, h_y > 0 (and rho-hat > 0 with the cell factor), and checks that z_rho_s has mean 0 and SD 1
           across the replicates.

Construction (per replicate r, from the heterogeneity_vs_regulation replicates X_Y_low_k_on and X_Y_high_k_on, its first 6,000 clones, 20 h)
  X_Y has no regulation, so X (gene_1) and Y (gene_2) of a cell are independent once the cell's k_on is fixed.
  1. The 6,000 clones of each configuration are split at random into two halves: X is drawn from the first half, Y from the second,
     so X and Y never come from the same cell.
  2. Each of n_twins pseudo-clones gets an independent coin for X (low or high k_on) and for Y (low or high k_on). X's twin pair is
     gene_1 of a clone of X's configuration, Y's twin pair is gene_2 of a clone of Y's configuration.
     -> each gene keeps its twin structure (h > 0 from the mixture of states), X's state says nothing about Y's: rho_s = 0 exactly.
  3. Optional per-cell factor (cell_factor_cvs > 0): both genes of a cell are multiplied by s_cell (log-normal, mean 1, CV cv, one draw per
     cell, independent between sisters) with stochastic rounding to integers, as the cell-level capture factor of
     extended_figures/capture_thinning/analysis_code/score_capture_thinning.py (measure(), p = 1, not normalised).
     -> a within-cell X-Y correlation rho-hat that is not inherited, so still rho_s = 0.
  4. Scored with the package (twin_stats, variance = "exact").
  The same pseudo-clones are used for every cv of a replicate (only the cell factor changes).

Inputs   : independent_states_settings.json (next to this script, or the path given as the only argument).
Outputs  : <out_dir>/independent_states_null_z_scores.csv  one row per replicate x cv: replicate, cell_factor_cv, N, n_x_high, n_y_high, rho, rho_s,
                                                           h_x, h_y, sigma_rho, sigma_rho_s, sigma_rho_Delta, z_rho, z_rho_s, z_rho_Delta
           <out_dir>/independent_states_null_summary.csv     one row per cv: mean rho-hat, h_x, h_y; mean and SD of rho_s across replicates,
                                                           mean sigma_rho_s, SD ratio; mean and SD of z_rho_s; fraction |z_rho_s| > 1.96 and > 2.326
Requires : numpy, pandas, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : one sequential pass over each ~1 GB archive up to the last replicate needed (the two archives in parallel) + < 1 s per replicate.
Usage    : python3 independent_states_null.py [settings.json]      (SLURM: run_independent_states_null.sbatch)
"""
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from twinfer.inference.analytical_z_scores import twin_stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "heterogeneity_vs_regulation" / "analysis_code"))
sys.path.append(str(HERE.parents[2]))                                  # paper_analysis/simulate_and_compress.py
from simulate_and_compress import read_settings
import twin_coexpression_decomposition_z_scores as heterogeneity     # heterogeneity_vs_regulation archive reader

CONFIGS = ("X_Y_low_k_on", "X_Y_high_k_on")
GENE_X, GENE_Y = heterogeneity.GENES                                                               # gene_1_mRNA, gene_2_mRNA
COLUMNS = ["rho", "rho_s", "h_x", "h_y", "sigma_rho", "sigma_rho_s", "sigma_rho_Delta", "z_rho", "z_rho_s", "z_rho_Delta"]


def cell_factor(x, y, cv, rng):
    """Multiply both genes of every cell by one log-normal factor (mean 1, CV cv), stochastic rounding; x, y: (N, 2) counts, one cell per entry."""
    if cv == 0:
        return x, y
    sigma = np.sqrt(np.log(1 + cv ** 2))
    s = rng.lognormal(-sigma ** 2 / 2, sigma, size=x.shape)                                # one factor per cell (pair i, sister k)
    out = []
    for counts in (x, y):
        scaled = counts * s
        base = np.floor(scaled)
        out.append((base + (rng.random(scaled.shape) < (scaled - base))).astype(np.int64))
    return out[0], out[1]


def pseudo_clones(low, high, n_twins, rng):
    """X and Y twin pairs with independent low / high states, from disjoint clones. low, high: {gene: (6000, 2)}. Returns x, y, n_x_high, n_y_high."""
    n_clones = heterogeneity.N_CLONES
    halves = {c: np.split(rng.permutation(n_clones), 2) for c in CONFIGS}                 # [X half, Y half] of each configuration
    arrays = {"X_Y_low_k_on": low, "X_Y_high_k_on": high}
    picked = {}
    for gene, half in ((GENE_X, 0), (GENE_Y, 1)):
        high_state = rng.random(n_twins) < 0.5                                             # this gene's coin, independent of the other gene's
        x = np.empty((n_twins, 2), dtype=np.int64)
        for config, mask in (("X_Y_low_k_on", ~high_state), ("X_Y_high_k_on", high_state)):
            clones = rng.choice(halves[config][half], mask.sum(), replace=False)
            x[mask] = arrays[config][gene][clones]
        picked[gene] = (x, int(high_state.sum()))
    (x, nx), (y, ny) = picked[GENE_X], picked[GENE_Y]
    return x, y, nx, ny


def score_replicate(replicate, tables, settings):
    """Rows (one per cv) of one replicate."""
    low = {g: tables["X_Y_low_k_on"][replicate][g][: heterogeneity.N_CLONES] for g in heterogeneity.GENES}       # the first 6,000 clones
    high = {g: tables["X_Y_high_k_on"][replicate][g][: heterogeneity.N_CLONES] for g in heterogeneity.GENES}
    x0, y0, nx, ny = pseudo_clones(low, high, settings["n_twins"], np.random.default_rng([settings["seed"], replicate]))
    rows = []
    for i, cv in enumerate(settings["cell_factor_cvs"]):
        x, y = cell_factor(x0, y0, cv, np.random.default_rng([settings["seed"], replicate, i]))
        st = twin_stats(x, y, variance="exact")
        rows.append(dict(replicate=replicate, cell_factor_cv=cv, N=len(x), n_x_high=nx, n_y_high=ny, **{c: float(st[c]) for c in COLUMNS}))
    return rows


def summarise(table):
    """One row per cv: rho-hat, h, spread of rho_s across replicates against sigma_rho_s, and the calibration of z_rho_s."""
    rows = []
    for cv, d in table.groupby("cell_factor_cv"):
        z = d["z_rho_s"]
        rows.append(dict(cell_factor_cv=cv, n_replicates=len(d), mean_rho=d["rho"].mean(), mean_h_x=d["h_x"].mean(), mean_h_y=d["h_y"].mean(),
                         mean_rho_s=d["rho_s"].mean(), sd_rho_s=d["rho_s"].std(ddof=1), mean_sigma_rho_s=d["sigma_rho_s"].mean(),
                         sd_ratio=d["rho_s"].std(ddof=1) / d["sigma_rho_s"].mean(), mean_z_rho_s=z.mean(), sd_z_rho_s=z.std(ddof=1),
                         frac_abs_z_rho_s_gt_1p96=(z.abs() > 1.96).mean(), frac_abs_z_rho_s_gt_2p326=(z.abs() > 2.326).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    settings_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "independent_states_settings.json"
    settings = read_settings(settings_path, ["archives_dir", "out_dir"])
    first, last = settings["replicates"]
    replicates = list(range(first, last + 1))
    jobs = [(os.path.join(settings["archives_dir"], f"{c}.tar.gz"), set(replicates)) for c in CONFIGS]
    if settings["workers"] > 1:
        with mp.Pool(min(settings["workers"], len(jobs))) as pool:
            loaded = pool.map(heterogeneity.load_archive, jobs)
    else:
        loaded = [heterogeneity.load_archive(j) for j in jobs]
    tables = dict(loaded)
    print(f"read replicates {first}-{last} of {', '.join(CONFIGS)}", flush=True)

    table = pd.DataFrame([row for replicate in replicates for row in score_replicate(replicate, tables, settings)])
    summary = summarise(table)
    os.makedirs(settings["out_dir"], exist_ok=True)
    table.to_csv(os.path.join(settings["out_dir"], "independent_states_null_z_scores.csv"), index=False)
    summary.to_csv(os.path.join(settings["out_dir"], "independent_states_null_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(4).to_string(index=False) if len(replicates) <= 3 else summary.round(4).to_string(index=False))
    print(f"wrote {settings['out_dir']}/independent_states_null_z_scores.csv and independent_states_null_summary.csv")
