"""z-scores of the directed score T = sign(rho_cross) * (|rho_cross| - |rho_s|) for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (box plots of the z-scores, plot_code/plot_directed_score_z.py).
Score    : for each direction d in {xy, yx}:  T_d = sign(r_d) * (|r_d| - |rho_s|),   r_xy = rho_dag_xy = corr(X(t1), Y(t2)), r_yx = rho_dag_yx,
           rho_s = twin-shared correlation at t2 (rho_s_tb of the z-score table). Null: |rho_cross| = |rho_s| (T = 0).
Design   : the same clone split as twin_cross_correlation_z_scores.py (seed 101010 + rep, split 1 : 1 : 2, which sister is measured at t_a).
           r_d uses the cross group and C uses the 1500 twin pairs at t_b. With --include-singletons,
           the late cross sisters also enter the shared rank pool. rho_s_check compares C with the source table.
Direction test: we recompute z = (|r_d| - |rho_s|) / jackknife standard error on the split with the package to avoid reusing scores from older tables.
Two further z-scores per direction, both = T / SD(T) (z_boot) or D / SD (z_h):
  z_boot   clone bootstrap: cross pairs and t_b twin pairs resampled with replacement (same rank pools as the observed data),
           r and C recomputed, SD of T over --n-boot resamples.
  z_h      auxiliary h-corrected score for D_d = |r_d| - |rho_s| (no sign) over
           sd_h_d = sqrt( (1 - r_d^2)^2 / (N_cross - 1)  +  (1 - C^2)^2 (1 + h_x h_y) / (2 N_twins) )
           ρ_cross part: Spearman variance of N_cross independent pairs (one clone each). ρ_s part: each t_b twin pair gives two cross-sister products
           (2 N_twins), which share a clone, so the variance is inflated by (1 + h_x h_y) (h_x, h_y = sister correlations at t_b, floored at 0, as in
           the package's sigma_rho_s). Checked against the spread over the 100 independent systems (6000 and 12,000 clones). Direction calls use the direction test (jackknife).
Output   : analysis_data/directed_score_z_scores.csv, one row per scenario x replicate (columns r_/T_/D_/sd_h/z_h/sd_boot/z_boot/z_rho_dag_minus_rho_s with suffix _xy and _yx, and rho_s, rho_s_check);
           analysis_data/directed_score_z_validation.csv, per scenario and direction: empirical SD of T over the replicates (the replicates are
           independent simulations, so this is the true sampling SD) next to the median analytic and bootstrap SD, and the fraction |z| > 1.96.
Usage    : python directed_score_z_scores.py [--reps 0-99] [--jobs 8] [--n-boot 200] [--simulation-dir DIR] [--z-table CSV] [--include-singletons] [--out CSV]
"""
# %% Imports
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores import SCENARIOS, find_file, COLUMNS, GENES
from twinfer.inference.numerical_z_scores import corrected_cross_jackknife
from twinfer.inference.covariance_decomposition_z_scores import average_rank, clone_twin_stats_matrix
from twinfer.simulation.sample_cells import split_clones


# %% Functions
def centred_ranks(v):
    """Average ranks minus their mean."""
    r = average_rank(v)
    return r - r.mean()


def corr(a, b):
    """Spearman correlation of two arrays (standardized ranks; the r of the former corr_and_variance)."""
    x, y = centred_ranks(a), centred_ranks(b)
    x, y = x / np.sqrt((x ** 2).mean()), y / np.sqrt((y ** 2).mean())
    return (x * y).mean()


def shared_C(twins_xy, cross_t2_xy):
    """C (clone-weighted, as the package) of the t_b cells: twin pairs (n, 2, 2 genes) + cross sisters as singletons (m, 2 genes)."""
    n, m = len(twins_xy), len(cross_t2_xy)
    values = np.concatenate([twins_xy.reshape(2 * n, 2), cross_t2_xy])
    clone = np.concatenate([np.repeat(np.arange(n), 2), n + np.arange(m)])
    return float(clone_twin_stats_matrix(values[:, :1], values[:, 1:], clone, keys=["rho_s"], include_singletons=True)["rho_s"][0, 0])  # singletons here are deliberate (cross sisters); keep them


def h_corrected_z(r, C, h_x, h_y, n_cross, n_twins):
    """z_h = (|r| - |rho_s|) / sqrt((1 - r^2)^2 / (n_cross - 1) + (1 - C^2)^2 (1 + h_x h_y) / (2 n_twins)); returns (D, sd, z). See the header."""
    hh = max(float(h_x), 0.0) * max(float(h_y), 0.0)
    D = abs(r) - abs(C)
    sd = np.sqrt((1 - r ** 2) ** 2 / (n_cross - 1) + (1 - C ** 2) ** 2 * (1 + hh) / (2 * n_twins))
    return D, sd, D / sd


def one(job):
    """Directed score of one replicate: the package's cross group and t_b twins are rebuilt, the shared correlation C is taken from the twins, and for both directions the score |rho_cross| - |C| gets a bootstrap SD (resampling cross and twin pairs) and an h-corrected SD; returns the row."""
    sim_dir, scenario, rep, t_a, t_b, split, n_boot, z_row = job
    include_singletons = z_row.get("include_singletons", False)
    table = pd.read_csv(find_file(sim_dir, scenario, rep), usecols=COLUMNS)
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + rep)
    twins_a, twins_b, cross = split_clones(both, split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    a = rows_a.reindex(list(zip(cross, sister_a)))[GENES].to_numpy(float)          # cross group at t_a (cells x 2 genes)
    b = rows_b.reindex(list(zip(cross, 3 - sister_a)))[GENES].to_numpy(float)      # cross group at t_b
    tw = rows_b.reindex(list(zip(np.repeat(twins_b, 2), np.tile([1, 2], len(twins_b)))))[GENES].to_numpy(float).reshape(len(twins_b), 2, 2)
    out = dict(scenario=scenario, rep=rep)
    C = shared_C(tw, b if include_singletons else b[:0])
    out.update(corrected_cross_jackknife(cross, a, b, twins_b, tw, include_singletons=include_singletons))
    out["rho_s"] = C
    out["rho_s_check"] = abs(C - z_row["rho_s_tb"])
    pairs = {"xy": (a[:, 0], b[:, 1]), "yx": (a[:, 1], b[:, 0])}
    stats = {}
    for d, (u, v) in pairs.items():
        r = corr(u, v)
        T = np.sign(r) * (abs(r) - abs(C))
        stats[d] = (r, T)
        out.update({f"r_{d}": r, f"T_{d}": T})
        out[f"D_{d}"], out[f"sd_h_{d}"], out[f"z_h_{d}"] = h_corrected_z(r, C, z_row["h_x_tb"], z_row["h_y_tb"], len(cross), len(twins_b))
    boot = np.empty((n_boot, 2))
    brng = np.random.RandomState(10 ** 6 + 101010 + rep)
    for k in range(n_boot):
        ic = brng.randint(0, len(cross), len(cross))                               # resample cross pairs
        it = brng.randint(0, len(twins_b), len(twins_b))                           # resample t_b twin pairs
        Cb = shared_C(tw[it], b[ic] if include_singletons else b[:0])
        for j, (u, v) in enumerate((("xy", (a[ic, 0], b[ic, 1])), ("yx", (a[ic, 1], b[ic, 0])))):
            rb = np.corrcoef(centred_ranks(v[0]), centred_ranks(v[1]))[0, 1]
            boot[k, j] = np.sign(rb) * (abs(rb) - abs(Cb))
    for j, d in enumerate(("xy", "yx")):
        out[f"sd_boot_{d}"] = boot[:, j].std(ddof=1)
        out[f"z_boot_{d}"] = stats[d][1] / out[f"sd_boot_{d}"]
    return out


def validation(table):
    """Per scenario and direction: mean and empirical SD of the score, median bootstrap and h-corrected SDs, and mean, SD and fraction beyond 1.96 of the z-scores built with each SD."""
    rows = []
    for s in SCENARIOS:
        t = table[table.scenario == s]
        for d in ("xy", "yx"):
            row = dict(scenario=s, direction=d, mean_T=t[f"T_{d}"].mean(), empirical_sd_T=t[f"T_{d}"].std(ddof=1))
            for m in ("boot", "h"):
                row[f"median_sd_{m}"] = t[f"sd_{m}_{d}"].median()
                row[f"mean_z_{m}"] = t[f"z_{m}_{d}"].mean()
                row[f"sd_z_{m}"] = t[f"z_{m}_{d}"].std(ddof=1)
                row[f"frac_abs_z_gt_1.96_{m}"] = (t[f"z_{m}_{d}"].abs() > 1.96).mean()
            rows.append(row)
    return pd.DataFrame(rows)


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--include-singletons", action="store_true",
                    help="include late cross sisters in the shared rank pool, matching the input table")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--z-table", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", "directed_score_z_scores.csv"))
    a = ap.parse_args()
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    z = pd.read_csv(a.z_table).set_index(["scenario", "rep"])
    cols = ["rho_s_tb", "h_x_tb", "h_y_tb"]
    jobs = [(a.simulation_dir, s, rep, *a.time_points, a.split, a.n_boot,
             dict(z.loc[(s, rep)][cols], include_singletons=a.include_singletons))
            for rep in range(int(lo), int(hi) + 1) for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        table = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    table.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} rows; max |C - C_tb| = {table.rho_s_check.max():.2e}")
    val = validation(table)
    val.to_csv(a.out.replace("directed_score_z_scores", "directed_score_z_validation"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(val[["scenario", "direction", "mean_T", "empirical_sd_T", "median_sd_h", "median_sd_boot"]].round(4).to_string())
