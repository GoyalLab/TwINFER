"""z-scores of the directed score T = sign(rho_cross) * (|rho_cross| - |rho_s|) for the six causal_direction_inference scenarios.

Figure   : causal_direction_inference (box plots of the z-scores, plot_code/plot_directed_score_z.py).
Score    : for each direction d in {xy, yx}:  T_d = sign(r_d) * (|r_d| - |rho_s|),   r_xy = rho_dag_xy = corr(X(t1), Y(t2)), r_yx = rho_dag_yx,
           rho_s = twin-shared correlation at t2 (rho_s_tb of the z-score table). Null: |rho_cross| = |rho_s| (T = 0).
Design   : the same clone split as twin_cross_correlation_z_scores.py (seed 101010 + rep, split 1 : 1 : 2, which sister is measured at t_a).
           r_d comes from the cross group (3000 pairs); C from the t_b group: the 1500 twin pairs + the cross sister measured at t_b (singletons),
           with the package's clone-weighted statistics (clone_twin_stats_matrix), so the observed C equals rho_s_tb (checked, reported as max |difference|).
[2026-12-03] z_an, z_anpkg and z_sw (sandwich variances) removed (user: the sandwich is a terrible estimate); the direction test is the package's z_dir
           (exact variance), copied from the z table (columns z_dir_xy, z_dir_yx) when it has them. The former text:
Three z-scores per direction, all = T / SD(T):
  z_an     analytic sandwich (influence-function) variance, no null plugged in:  Var(T) = Var(r) + Var(C), r and C from disjoint clones.
           Var(r) = var_i(u_i) / N_cross with u_i = x~_i y~_i - r (x~_i^2 + y~_i^2) / 2 (x~, y~ = standardized ranks in the cross group);
           Var(C) the same with the per-twin term (x~_a y~_b + x~_b y~_a) / 2 over the twin pairs at t_b (ranks of the t_b cells).
  z_anpkg  Var(r) as above, Var(C) = sigma_rho_s_tb^2 of the package (clone-weighted formula with the observed S, h_x, h_y).
  z_boot   clone bootstrap: cross pairs and t_b twin pairs resampled with replacement (the cross sisters stay in the t_b rank set as singletons),
           r and C recomputed, SD of T over --n-boot resamples.
  z_h      [2026-11-17, the direction test of the figure] D_d = |r_d| - |rho_s| (no sign) over
           sd_h_d = sqrt( (1 - r_d^2)^2 / (N_cross - 1)  +  (1 - C^2)^2 (1 + h_x h_y) / (2 N_twins) )
           ρ_cross part: Spearman variance of N_cross independent pairs (one clone each). ρ_s part: each t_b twin pair gives two cross-sister products
           (2 N_twins), which share a clone, so the variance is inflated by (1 + h_x h_y) (h_x, h_y = sister correlations at t_b, floored at 0, as in
           the package's sigma_rho_s). Checked against the spread over the 100 independent systems (6000 and 12,000 clones). Direction d is called when
           z_h_d > 1.96 (two-sided p < 0.05 with a positive sign; a negative z means |rho_cross| < |rho_s|, no direction).
  z_sw     [2026-11-17, sandwich direction z; replaces z_h as the figure's direction test] D_d = |r_d| - |rho_s| over sd_an_d = sqrt(Var(r_d) + Var(C)),
           both sandwich variances from the system's own units (cross pairs for r_d, twin pairs at t_b for C, so the twin dependence is in the unit).
           Checked over the 100 systems of 12,000 clones: SD of r and of C within ~10 % of the spread across systems; with |rho_s| large (mutual
           repression, C = -0.26) the sandwich SD of C matches the spread (0.0093 vs 0.0095) where the formula of z_h overestimates it (0.0124),
           so z_sw calls the direction in 82 % of those systems vs 55 % with z_h; no-edge directions: 0 calls with either (conservative near 0).
Output   : analysis_data/directed_score_z_scores.csv, one row per scenario x replicate (columns r_/T_/D_/sd_h/z_h/sd_boot/z_boot/z_dir with suffix _xy and _yx, and rho_s, rho_s_check);
           analysis_data/directed_score_z_validation.csv, per scenario and direction: empirical SD of T over the replicates (the replicates are
           independent simulations, so this is the true sampling SD) next to the median analytic and bootstrap SD, and the fraction |z| > 1.96.
Usage    : python directed_score_z_scores.py [--reps 0-99] [--jobs 8] [--n-boot 200] [--simulation-dir DIR] [--z-table CSV] [--out CSV]
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores import SCENARIOS, find_file, COLUMNS, GENES
from twinfer.inference.covariance_decomposition_z_scores import _split_clones, average_rank, clone_twin_stats_matrix


def centred_ranks(v):
    r = average_rank(v)
    return r - r.mean()


# def corr_and_variance(a, b):      [2026-12-03 removed: sandwich variance; corr() below gives the same r]
    # """Spearman correlation of two arrays and its sandwich variance (standardized ranks, influence function)."""
    # x, y = centred_ranks(a), centred_ranks(b)
    # x, y = x / np.sqrt((x ** 2).mean()), y / np.sqrt((y ** 2).mean())
    # r = (x * y).mean()
    # u = x * y - r * (x ** 2 + y ** 2) / 2
    # return r, u.var(ddof=1) / len(a)


def corr(a, b):
    """[2026-12-03] Spearman correlation of two arrays (standardized ranks; the r of the former corr_and_variance, without its sandwich variance)."""
    x, y = centred_ranks(a), centred_ranks(b)
    x, y = x / np.sqrt((x ** 2).mean()), y / np.sqrt((y ** 2).mean())
    return (x * y).mean()


def shared_C(twins_xy, cross_t2_xy):
    """C (clone-weighted, as the package) of the t_b cells: twin pairs (n, 2, 2 genes) + cross sisters as singletons (m, 2 genes)."""
    n, m = len(twins_xy), len(cross_t2_xy)
    values = np.concatenate([twins_xy.reshape(2 * n, 2), cross_t2_xy])
    clone = np.concatenate([np.repeat(np.arange(n), 2), n + np.arange(m)])
    # return float(clone_twin_stats_matrix(values[:, :1], values[:, 1:], clone, keys=["C"])["C"][0, 0])   # [2026-11-18 renamed: C -> rho_s]
    # return float(clone_twin_stats_matrix(values[:, :1], values[:, 1:], clone, keys=["rho_s"])["rho_s"][0, 0])   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    return float(clone_twin_stats_matrix(values[:, :1], values[:, 1:], clone, keys=["rho_s"], include_singletons=True)["rho_s"][0, 0])   # [2026-11-22] singletons here are deliberate (cross sisters); keep them


# def twin_C_variance(twins_xy, cross_t2_xy):      [2026-12-03 removed: sandwich variance]
    # """Sandwich variance of C over the twin pairs at t_b (ranks over all t_b cells, twin pairs weighted as in the statistic)."""
    # n = len(twins_xy)
    # values = np.concatenate([twins_xy.reshape(2 * n, 2), cross_t2_xy])
    # ranks = np.stack([average_rank(values[:, j]) for j in range(2)], 1)
    # twin = ranks[:2 * n].reshape(n, 2, 2)                                   # twin, sister, gene
    # twin = twin - twin.mean(axis=(0, 1))
    # Mx, My = (twin[:, :, 0] ** 2).mean(), (twin[:, :, 1] ** 2).mean()
    # x, y = twin[:, :, 0] / np.sqrt(Mx), twin[:, :, 1] / np.sqrt(My)
    # c = 0.5 * (x[:, 0] * y[:, 1] + x[:, 1] * y[:, 0])
    # C = c.mean()
    # u = c - C * ((x ** 2).mean(1) + (y ** 2).mean(1)) / 2
    # return u.var(ddof=1) / n


def h_corrected_z(r, C, h_x, h_y, n_cross, n_twins):
    """z_h = (|r| - |rho_s|) / sqrt((1 - r^2)^2 / (n_cross - 1) + (1 - C^2)^2 (1 + h_x h_y) / (2 n_twins)); returns (D, sd, z). See the header."""
    hh = max(float(h_x), 0.0) * max(float(h_y), 0.0)
    D = abs(r) - abs(C)
    sd = np.sqrt((1 - r ** 2) ** 2 / (n_cross - 1) + (1 - C ** 2) ** 2 * (1 + hh) / (2 * n_twins))
    return D, sd, D / sd


def one(job):
    sim_dir, scenario, rep, t_a, t_b, split, n_boot, z_row = job
    table = pd.read_csv(find_file(sim_dir, scenario, rep), usecols=COLUMNS)
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + rep)
    twins_a, twins_b, cross = _split_clones(both, split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    a = rows_a.reindex(list(zip(cross, sister_a)))[GENES].to_numpy(float)          # cross group at t_a (cells x 2 genes)
    b = rows_b.reindex(list(zip(cross, 3 - sister_a)))[GENES].to_numpy(float)      # cross group at t_b
    tw = rows_b.reindex(list(zip(np.repeat(twins_b, 2), np.tile([1, 2], len(twins_b)))))[GENES].to_numpy(float).reshape(len(twins_b), 2, 2)
    out = dict(scenario=scenario, rep=rep)
    C = shared_C(tw, b)
    # out["C"] = C   # [2026-11-18 renamed: C -> rho_s]
    out["rho_s"] = C
    # out["C_check"] = abs(C - z_row["C_tb"])   # [2026-11-18 renamed: C -> rho_s]
    out["rho_s_check"] = abs(C - z_row["rho_s_tb"])
    # var_C = twin_C_variance(tw, b)      [2026-12-03 removed: sandwich variance]
    # sd_C_pkg = float(z_row["sigma_C_tb"])   # [2026-11-18 renamed: C -> rho_s]
    # sd_C_pkg = float(z_row["sigma_rho_s_tb"])      [2026-12-03 removed: only used by z_anpkg]
    pairs = {"xy": (a[:, 0], b[:, 1]), "yx": (a[:, 1], b[:, 0])}
    stats = {}
    for d, (u, v) in pairs.items():
        # r, var_r = corr_and_variance(u, v)      [2026-12-03 replaced: sandwich variance removed]
        r = corr(u, v)
        T = np.sign(r) * (abs(r) - abs(C))
        stats[d] = (r, T)
        # out.update({f"r_{d}": r, f"T_{d}": T, f"sd_an_{d}": np.sqrt(var_r + var_C), f"sd_anpkg_{d}": np.sqrt(var_r + sd_C_pkg ** 2)})      [2026-12-03 replaced: sandwich removed]
        # out[f"z_an_{d}"] = T / out[f"sd_an_{d}"]
        # out[f"z_anpkg_{d}"] = T / out[f"sd_anpkg_{d}"]
        out.update({f"r_{d}": r, f"T_{d}": T})
        out[f"D_{d}"], out[f"sd_h_{d}"], out[f"z_h_{d}"] = h_corrected_z(r, C, z_row["h_x_tb"], z_row["h_y_tb"], len(cross), len(twins_b))   # [2026-11-17]
        # out[f"z_sw_{d}"] = (abs(r) - abs(C)) / out[f"sd_an_{d}"]                 # [2026-11-17] sandwich direction z (header)      [2026-12-03 replaced: package z_dir]
        out[f"z_dir_{d}"] = float(z_row.get(f"z_dir_{d}", np.nan))              # [2026-12-03] the package direction test (exact variance), from the z table
    boot = np.empty((n_boot, 2))
    brng = np.random.RandomState(10 ** 6 + 101010 + rep)
    for k in range(n_boot):
        ic = brng.randint(0, len(cross), len(cross))                               # resample cross pairs
        it = brng.randint(0, len(twins_b), len(twins_b))                           # resample t_b twin pairs
        Cb = shared_C(tw[it], b[ic])
        for j, (u, v) in enumerate((("xy", (a[ic, 0], b[ic, 1])), ("yx", (a[ic, 1], b[ic, 0])))):
            rb = np.corrcoef(centred_ranks(v[0]), centred_ranks(v[1]))[0, 1]
            boot[k, j] = np.sign(rb) * (abs(rb) - abs(Cb))
    for j, d in enumerate(("xy", "yx")):
        out[f"sd_boot_{d}"] = boot[:, j].std(ddof=1)
        out[f"z_boot_{d}"] = stats[d][1] / out[f"sd_boot_{d}"]
    return out


def validation(table):
    rows = []
    for s in SCENARIOS:
        t = table[table.scenario == s]
        for d in ("xy", "yx"):
            row = dict(scenario=s, direction=d, mean_T=t[f"T_{d}"].mean(), empirical_sd_T=t[f"T_{d}"].std(ddof=1))
            # for m in ("an", "anpkg", "boot"):   # [2026-11-17 replaced: z_h added]
            # for m in ("an", "anpkg", "boot", "h"):      [2026-12-03 replaced: sandwich z_an / z_anpkg removed]
            for m in ("boot", "h"):
                row[f"median_sd_{m}"] = t[f"sd_{m}_{d}"].median()
                row[f"mean_z_{m}"] = t[f"z_{m}_{d}"].mean()
                row[f"sd_z_{m}"] = t[f"z_{m}_{d}"].std(ddof=1)
                row[f"frac_abs_z_gt_1.96_{m}"] = (t[f"z_{m}_{d}"].abs() > 1.96).mean()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="0-99")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(figure_data, "simulation_data"))
    ap.add_argument("--z-table", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))
    ap.add_argument("--out", default=os.path.join(figure_data, "analysis_data", "directed_score_z_scores.csv"))
    a = ap.parse_args()
    lo, hi = a.reps.split("-") if "-" in a.reps else (a.reps, a.reps)
    z = pd.read_csv(a.z_table).set_index(["scenario", "rep"])
    # jobs = [(a.simulation_dir, s, rep, *a.time_points, a.split, a.n_boot, z.loc[(s, rep)][["C_tb", "sigma_C_tb"]].to_dict())   # [2026-11-17 replaced: h for z_h]
    # jobs = [(a.simulation_dir, s, rep, *a.time_points, a.split, a.n_boot, z.loc[(s, rep)][["C_tb", "sigma_C_tb", "h_x_tb", "h_y_tb"]].to_dict())   # [2026-11-18 renamed: C -> rho_s]
    # jobs = [(a.simulation_dir, s, rep, *a.time_points, a.split, a.n_boot, z.loc[(s, rep)][["rho_s_tb", "sigma_rho_s_tb", "h_x_tb", "h_y_tb"]].to_dict())
    #         for rep in range(int(lo), int(hi) + 1) for s in SCENARIOS]      [2026-12-03 replaced: + z_dir of the z table]
    cols = ["rho_s_tb", "sigma_rho_s_tb", "h_x_tb", "h_y_tb"] + [c for c in ("z_dir_xy", "z_dir_yx") if c in z.columns]
    jobs = [(a.simulation_dir, s, rep, *a.time_points, a.split, a.n_boot, z.loc[(s, rep)][cols].to_dict())
            for rep in range(int(lo), int(hi) + 1) for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        table = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    table.to_csv(a.out, index=False)
    # print(f"wrote {a.out}: {len(table)} rows; max |C - C_tb| = {table.C_check.max():.2e}")   # [2026-11-18 renamed: C -> rho_s]
    print(f"wrote {a.out}: {len(table)} rows; max |C - C_tb| = {table.rho_s_check.max():.2e}")
    val = validation(table)
    val.to_csv(a.out.replace("directed_score_z_scores", "directed_score_z_validation"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    # print(val[["scenario", "direction", "mean_T", "empirical_sd_T", "median_sd_an", "median_sd_anpkg", "median_sd_boot"]].round(4).to_string())      [2026-12-03 replaced: sandwich removed]
    print(val[["scenario", "direction", "mean_T", "empirical_sd_T", "median_sd_h", "median_sd_boot"]].round(4).to_string())
