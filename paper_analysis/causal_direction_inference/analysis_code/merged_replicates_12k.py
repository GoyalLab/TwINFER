"""Does the signal improve with twice the cells? Merge two replicates into one 12,000-clone system and score it (causal_direction_inference).
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Figure   : causal_direction_inference (control analysis; not a panel).
Design   : replicate 2p and 2p+1 of a scenario (independent simulations with the same parameters) are stacked into one system of 12,000 clones
           (clone ids of the second replicate + 6000), p = 0..49 for --reps 0-99. Same pipeline as the 6,000-clone analysis: time points 1 h and 20 h,
           split 1 : 1 : 2 (now 3000 twin pairs at t1, 3000 at t2, 6000 cross pairs), seed 101010 + p, no multiple-testing correction.
Output   : analysis_data/merged_12k/twin_cross_correlation_z_scores_12k.csv   (columns of twin_cross_correlation_z_scores.csv; rep = merged-system index p)
           analysis_data/merged_12k/directed_score_z_scores_12k.csv          (columns of directed_score_z_scores.csv: r, T, D, sd_h, z_h, sd_boot, z_boot, z_dir, _xy and _yx;
                                                                              [2026-12-03] z_dir = the package direction test (exact variance; was named z_sw),
                                                                              the sandwich columns sd_an / sd_anpkg / z_an / z_anpkg removed)
           analysis_data/merged_12k/comparison_6000_vs_12000.csv             detection rates and SD of T, 6000 vs 12000 clones (6000: 100 systems, 12000: 50)
Note     : permutations for p_delta / z_gamma are NOT needed here (--n-permutations 2, those two columns are meaningless in this file).
Input    : [2026-11-29] default (--source merged): the stored systems simulation_data/merged_12k/<scenario>.tar.gz (made by
           paper_analysis/merge_simulations_12k.py); --source replicates stacks the 6,000-clone files here (same result).
Usage    : python merged_replicates_12k.py [--reps 0-199] [--jobs 8] [--n-boot 0] [--source merged]
           [2026-11-29] defaults = the final run (--reps 0-199 = 100 systems, --out-dir analysis_data/merged_12k_100systems).
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_cross_correlation_z_scores import SCENARIOS, find_file, COLUMNS, GENES
from twin_cross_correlation_z_scores import load_merged_systems, MERGED_FOLDER      # [2026-11-29] reader of the 12,000-clone systems
# from directed_score_z_scores import shared_C, corr_and_variance, twin_C_variance, centred_ranks, validation   # [2026-11-17 replaced: + h_corrected_z]
# from directed_score_z_scores import shared_C, corr_and_variance, twin_C_variance, centred_ranks, validation, h_corrected_z      [2026-12-03 replaced: sandwich removed]
from directed_score_z_scores import shared_C, corr, centred_ranks, validation, h_corrected_z
from twinfer.inference.covariance_decomposition_z_scores import _split_clones, infer_with_twinfer
# VARIANCE = "sandwich"               # [2026-11-18] --variance; set in main(), inherited by the workers   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
VARIANCE = "exact"                  # [2026-11-22] --variance; set in main(), inherited by the workers
INCLUDE_SINGLETONS = False          # [2026-11-22] --include-singletons: cross sisters also in the t_b statistics (as before 2026-11-22)


SOURCE = "merged"                   # [2026-11-29] --source: merged = the 12,000-clone systems of simulation_data/merged_12k (default); replicates = stack 2p, 2p+1 here
SYSTEMS = {}                        # [2026-11-29] {scenario: {p: table}}, filled in main() before the workers start (inherited by fork)


def merged_table(sim_dir, scenario, p, time_points):
    if SOURCE == "merged":          # [2026-11-29] the stored system p (= replicates 2p and 2p + 1, clone ids of the second + 6000), already at time_points
        return SYSTEMS[scenario][p].copy()                    # a copy, so no caller can change the shared table
    parts = []
    for k, rep in enumerate((2 * p, 2 * p + 1)):
        t = pd.read_csv(find_file(sim_dir, scenario, rep), usecols=COLUMNS)
        t = t[t["time_step"].isin(time_points)].copy()
        t["clone_id"] = t["clone_id"] + 6000 * k
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def directed_scores(table, p, z_row, t_a, t_b, split, n_boot):
    """Same computation as directed_score_z_scores.one, on an in-memory table."""
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + p)
    twins_a, twins_b, cross = _split_clones(both, split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    a = rows_a.reindex(list(zip(cross, sister_a)))[GENES].to_numpy(float)
    b = rows_b.reindex(list(zip(cross, 3 - sister_a)))[GENES].to_numpy(float)
    tw = rows_b.reindex(list(zip(np.repeat(twins_b, 2), np.tile([1, 2], len(twins_b)))))[GENES].to_numpy(float).reshape(len(twins_b), 2, 2)
    out = {}
    # C = shared_C(tw, b)   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    bt = b if INCLUDE_SINGLETONS else b[:0]               # [2026-11-22] cross sisters in the t_b cells only with --include-singletons
    C = shared_C(tw, bt)
    # out["C"], out["C_check"] = C, abs(C - z_row["C_tb"])   # [2026-11-18 renamed: C -> rho_s]
    out["rho_s"], out["rho_s_check"] = C, abs(C - z_row["rho_s_tb"])
    # var_C, sd_C_pkg = twin_C_variance(tw, b), float(z_row["sigma_C_tb"])   # [2026-11-18 renamed: C -> rho_s]
    # var_C, sd_C_pkg = twin_C_variance(tw, b), float(z_row["sigma_rho_s_tb"])   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # var_C, sd_C_pkg = twin_C_variance(tw, bt), float(z_row["sigma_rho_s_tb"])      [2026-12-03 removed: sandwich variance]
    stats = {}
    for d, (u, v) in {"xy": (a[:, 0], b[:, 1]), "yx": (a[:, 1], b[:, 0])}.items():
        # r, var_r = corr_and_variance(u, v)      [2026-12-03 replaced: sandwich variance removed]
        r = corr(u, v)
        T = np.sign(r) * (abs(r) - abs(C))
        stats[d] = T
        # out.update({f"r_{d}": r, f"T_{d}": T, f"sd_an_{d}": np.sqrt(var_r + var_C), f"sd_anpkg_{d}": np.sqrt(var_r + sd_C_pkg ** 2)})      [2026-12-03 replaced: sandwich removed]
        # out[f"z_an_{d}"], out[f"z_anpkg_{d}"] = T / out[f"sd_an_{d}"], T / out[f"sd_anpkg_{d}"]
        out.update({f"r_{d}": r, f"T_{d}": T})
        out[f"D_{d}"], out[f"sd_h_{d}"], out[f"z_h_{d}"] = h_corrected_z(r, C, z_row["h_x_tb"], z_row["h_y_tb"], len(cross), len(twins_b))   # [2026-11-17] the direction test
        # out[f"z_sw_{d}"] = (abs(r) - abs(C)) / out[f"sd_an_{d}"]                 # [2026-11-17] sandwich direction z (see directed_score_z_scores.py)      [2026-12-03 removed: z_dir set in one()]
    if n_boot == 0:                                    # scores only: no bootstrap (each resample costs about 2 s at 12,000 clones)
        for d in ("xy", "yx"):
            out[f"sd_boot_{d}"] = out[f"z_boot_{d}"] = np.nan
        return out
    boot = np.empty((n_boot, 2))
    brng = np.random.RandomState(10 ** 6 + 101010 + p)
    for k in range(n_boot):
        ic = brng.randint(0, len(cross), len(cross))
        it = brng.randint(0, len(twins_b), len(twins_b))
        # Cb = shared_C(tw[it], b[ic])   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
        Cb = shared_C(tw[it], b[ic] if INCLUDE_SINGLETONS else b[:0])
        for j, (x, y) in enumerate(((a[ic, 0], b[ic, 1]), (a[ic, 1], b[ic, 0]))):
            rb = np.corrcoef(centred_ranks(x), centred_ranks(y))[0, 1]
            boot[k, j] = np.sign(rb) * (abs(rb) - abs(Cb))
    for j, d in enumerate(("xy", "yx")):
        out[f"sd_boot_{d}"] = boot[:, j].std(ddof=1)
        out[f"z_boot_{d}"] = stats[d] / out[f"sd_boot_{d}"]
    return out


def one(job):
    sim_dir, scenario, p, time_points, split, n_boot, n_perm = job
    table = merged_table(sim_dir, scenario, p, time_points)
    # z = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + p, correction="none", n_permutations=n_perm)   # [2026-11-18 replaced: --variance]
    # z = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + p, correction="none", n_permutations=n_perm, variance=VARIANCE)   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    z = infer_with_twinfer(table, GENES, time_points=time_points, split=tuple(split), seed=101010 + p, correction="none", n_permutations=n_perm, variance=VARIANCE,
                           include_singletons=INCLUDE_SINGLETONS)
    z.insert(0, "rep", p)
    z.insert(0, "scenario", scenario)
    d = directed_scores(table, p, z.iloc[0], *time_points, tuple(split), n_boot)
    # if VARIANCE in ("sandwich", "exact"):              # [2026-11-18] the direction test is the package's z_dir (same estimates and SDs as every figure; [2026-11-22] + exact)
    #     d["z_sw_xy"], d["z_sw_yx"] = float(z.iloc[0]["z_dir_xy"]), float(z.iloc[0]["z_dir_yx"])      [2026-12-03 replaced: sandwich removed, column named z_dir]
    d["z_dir_xy"], d["z_dir_yx"] = (float(z.iloc[0]["z_dir_xy"]), float(z.iloc[0]["z_dir_yx"])) if VARIANCE == "exact" else (np.nan, np.nan)   # package direction test (exact variance)
    return z, dict(scenario=scenario, rep=p, **d)


def compare(z6, z12, d6, d12):
    rows = []
    for s in SCENARIOS:
        for name, (t6, t12, col) in {"z_dag_xy": (z6, z12, "z_dag_xy"), "z_dag_yx": (z6, z12, "z_dag_yx"), "z_rho_s": (z6, z12, "z_rho_s_tb"),
                                     # "z_rho_Delta": (z6, z12, "z_rho_Delta_tb"), "z_boot_xy": (d6, d12, "z_boot_xy"), "z_boot_yx": (d6, d12, "z_boot_yx"),
                                     # "z_an_xy": (d6, d12, "z_an_xy"), "z_an_yx": (d6, d12, "z_an_yx")}.items():      [2026-12-03 replaced: sandwich z_an removed]
                                     "z_rho_Delta": (z6, z12, "z_rho_Delta_tb"), "z_boot_xy": (d6, d12, "z_boot_xy"), "z_boot_yx": (d6, d12, "z_boot_yx")}.items():
            a, b = t6.loc[t6.scenario == s, col], t12.loc[t12.scenario == s, col]
            rows.append(dict(scenario=s, statistic=name, n6000=len(a), n12000=len(b), median_z_6000=a.median(), median_z_12000=b.median(),
                             frac_abs_z_gt_1p96_6000=(a.abs() > 1.96).mean(), frac_abs_z_gt_1p96_12000=(b.abs() > 1.96).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    fd = os.path.join(project, "final_figure_data", "causal_direction_inference")
    ap = argparse.ArgumentParser()
    # ap.add_argument("--reps", default="0-99", help="replicate range to pair up (2p, 2p+1)")   # [2026-11-29 replaced: default = the final 100 systems]
    ap.add_argument("--reps", default="0-199", help="replicate range to pair up (2p, 2p+1); 0-199 = systems 0-99 (final)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=0, help="bootstrap resamples; 0 = scores only (default; 200 resamples take hours at 12,000 clones)")
    ap.add_argument("--n-permutations", type=int, default=2)
    ap.add_argument("--split", type=int, nargs=3, default=[1, 1, 2])
    ap.add_argument("--time-points", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--simulation-dir", default=os.path.join(fd, "simulation_data"))
    # ap.add_argument("--out-dir", default=os.path.join(fd, "analysis_data", "merged_12k"))   # [2026-11-29 replaced: default = the final folder]
    ap.add_argument("--out-dir", default=os.path.join(fd, "analysis_data", "merged_12k_100systems"))
    ap.add_argument("--source", default="merged", choices=["merged", "replicates"],
                    help="[2026-11-29] merged = the 12,000-clone systems in <simulation-dir>/merged_12k (default); replicates = stack replicates 2p, 2p+1 of the 6,000-clone files")
    # ap.add_argument("--variance", default="sandwich", choices=["sandwich", "package"], help="[2026-11-18] standard deviations of the z-scores (twinfer variance option)")   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # ap.add_argument("--variance", default="exact", choices=["exact", "sandwich", "package"], help=...)      [2026-12-03 replaced: sandwich removed]
    ap.add_argument("--variance", default="exact", choices=["exact", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = package default)")
    ap.add_argument("--include-singletons", action="store_true", help="[2026-11-22] cross sisters also enter the statistics at t_a / t_b (package include_singletons; before 2026-11-22 always)")
    a = ap.parse_args()
    VARIANCE = a.variance; INCLUDE_SINGLETONS = a.include_singletons
    SOURCE = a.source
    lo, hi = (a.reps.split("-") if "-" in a.reps else (a.reps, a.reps))
    pairs = range(int(lo) // 2, (int(hi) + 1) // 2)
    os.makedirs(a.out_dir, exist_ok=True)
    if SOURCE == "merged":          # [2026-11-29] read every needed system once, one process per archive
        with mp.Pool(min(a.jobs, len(SCENARIOS))) as pool:
            SYSTEMS.update(pool.map(load_merged_systems, [(a.simulation_dir, s, set(pairs), a.time_points) for s in SCENARIOS], chunksize=1))
        print(f"read {len(pairs)} systems of each of {len(SCENARIOS)} scenarios from {os.path.join(a.simulation_dir, MERGED_FOLDER)}")
    jobs = [(a.simulation_dir, s, p, a.time_points, a.split, a.n_boot, a.n_permutations) for p in pairs for s in SCENARIOS]
    with mp.Pool(a.jobs) as pool:
        res = pool.map(one, jobs, chunksize=1)
    z12 = pd.concat([r[0] for r in res], ignore_index=True)
    d12 = pd.DataFrame([r[1] for r in res])
    z12.to_csv(os.path.join(a.out_dir, "twin_cross_correlation_z_scores_12k.csv"), index=False)
    d12.to_csv(os.path.join(a.out_dir, "directed_score_z_scores_12k.csv"), index=False)
    ad = os.path.join(fd, "analysis_data")
    cmp = compare(pd.read_csv(os.path.join(ad, "twin_cross_correlation_z_scores.csv")), z12, pd.read_csv(os.path.join(ad, "directed_score_z_scores.csv")), d12)
    cmp.to_csv(os.path.join(a.out_dir, "comparison_6000_vs_12000.csv"), index=False)
    # print(f"wrote {len(z12)} merged systems to {a.out_dir}; max |C - C_tb| = {d12.C_check.max():.1e}")   # [2026-11-18 renamed: C -> rho_s]
    print(f"wrote {len(z12)} merged systems to {a.out_dir}; max |C - C_tb| = {d12.rho_s_check.max():.1e}")
