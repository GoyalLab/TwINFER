"""Dropout (Chan et al. / BEELINE procedure) on the heterogeneity_vs_regulation and causal_direction_inference simulations: score them after inducing dropouts and see how the
z-scores shift (heterogeneity_vs_regulation: z_rho, z_rho_s, z_rho_Delta at 20 h; causal_direction_inference: the same at 20 h plus the cross-time z_dag and the direction test z_rho_dag_minus_rho_s).

Dropout  : for every gene and every dataset = the cells MEASURED (heterogeneity_vs_regulation: the 2N cells of the N twin pairs scored at 20 h, separately for
           each N, for two states after the low / high k_on mixing; causal_direction_inference: the 12,000 cells measured at 1 h (both sisters of the 3000 twin
           pairs at 1 h + one sister of each of the 6000 cross clones) and, separately, the 12,000 measured at 20 h; the sisters are measured
           independently), the cells are sorted by the gene's expression (ties in
           random order) and each cell in the lowest q-th percentile is set to 0 with probability q / 100 (Chan et al.; BEELINE used q = 50, 70).
           A gene that is already 0 in at least q % of the cells does not change.
Scoring  : the final heterogeneity_vs_regulation analysis (heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py, imported unchanged):
           its scenario_data and twin_stats with the same loop as analyse_replicate (same replicates, fixed twin-pair order, variance "exact");
           the loop is repeated here because the dropout depends on N (the measured cells). N = 12,000 is left out (it stacks a second replicate, i.e. another dataset).
           The inference scenario is added with the package's classify_inference_scenario (correction "none", thresholds 1.96 / 1.96 / 1.96,
           p_rho_Delta), as the package assigns it.
           causal_direction_inference: causal_direction_inference/analysis_code/merged_replicates_12k.py, imported unchanged (one: infer_with_twinfer with the
           1 : 1 : 2 split and seed 101010 + system, variance "exact", + directed_scores); this script replaces merged_table by the dropped-out
           system. Six scenarios, systems as in settings (the final run: 0-99).
Seeds    : numpy default_rng([q, scenario index, replicate, N]) (heterogeneity_vs_regulation) and default_rng([3, q, scenario index, system]) (causal_direction_inference).
Check    : q = 0 must reproduce the shipped tables (heterogeneity_vs_regulation: final_figure_data/heterogeneity_vs_regulation/analysis_data/
           twin_covariance_decomposition_z_scores.csv, every scenario, replicate and N; causal_direction_inference: final_figure_data/causal_direction_inference/
           analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv); the script stops if it does not.
Settings : a json file (default dropout_settings.json next to this script; another path as the only argument): q values, replicates, N, jobs,
           output folder.
Outputs  : <out_dir>/fig2_dropout.csv       the columns of the heterogeneity_vs_regulation table + q, zero_x, zero_y (% zeros of each gene in the replicate's
                                            12,000 cells after dropout), inference_scenario
           <out_dir>/fig2_dropout_summary.csv  per scenario, q and N: median z, fraction |z| > threshold, fraction of each inference scenario,
                                            median % zeros
           <out_dir>/fig3_dropout.csv       the columns of the causal_direction_inference table + q, zero_x_tb, zero_y_tb (% zeros at 20 h after dropout)
           <out_dir>/fig3_directed_dropout.csv  the directed-score table of merged_replicates_12k + q
           <out_dir>/fig3_dropout_summary.csv  per scenario and q: median z and fraction |z| > threshold (20 h twin statistics, z_dag, z_rho_dag_minus_rho_s),
                                            fraction of each inference scenario at 20 h, median % zeros
Requires : numpy, pandas, the twinfer package (twinfer-code environment).
Runtime  : reading the archives (6 + 6, 100 systems each) dominates: ~10-20 min; scoring a few minutes on 32 cores.
Usage    : python score_dropout.py [settings.json]
"""
import json
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np
import pandas as pd

PROJECT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
PA = os.path.join(PROJECT, "code", "TwINFER", "paper_analysis")
sys.path.insert(0, os.path.join(PA, "heterogeneity_vs_regulation", "analysis_code"))
sys.path.insert(0, os.path.join(PA, "causal_direction_inference", "analysis_code"))
import twin_covariance_decomposition_z_scores as fig2                  # noqa: E402  heterogeneity_vs_regulation (final code)
import merged_replicates_12k as fig3                                   # noqa: E402  causal_direction_inference (final code)
from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario   # noqa: E402
from twinfer.simulation.sample_cells import split_clones   # noqa: E402

FIG2_DIR = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation")
SIM_DIR = os.path.join(FIG2_DIR, "simulation_data")
SHIPPED = os.path.join(FIG2_DIR, "analysis_data", "twin_covariance_decomposition_z_scores.csv")
FIG3_DIR = os.path.join(PROJECT, "final_figure_data", "causal_direction_inference")
FIG3_SIM_DIR = os.path.join(FIG3_DIR, "simulation_data")
FIG3_SHIPPED = os.path.join(FIG3_DIR, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv")
FIG3_Z = ["z_rho_tb", "z_rho_s_tb", "z_rho_Delta_tb", "z_dag_xy", "z_dag_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"]
FIG3_THRESHOLDS = {"z_rho_tb": 1.96, "z_rho_s_tb": 1.96, "z_rho_Delta_tb": 1.96, "z_dag_xy": 1.96, "z_dag_yx": 1.96, "z_rho_dag_minus_rho_s_xy": 1.96, "z_rho_dag_minus_rho_s_yx": 1.96}
Z_COLUMNS = ["z_rho", "z_rho_s", "z_rho_Delta"]
THRESHOLDS = {"z_rho": 1.96, "z_rho_s": 1.96, "z_rho_Delta": 1.96}  # the package's classification thresholds
ORIGINAL_SCENARIO_DATA = fig2.scenario_data
Q = 0                                                                  # set in each worker before scoring
ZEROS = {}                                                             # (scenario index, rep) -> (% zeros x, % zeros y), per worker


def dropout(values, q, rng):
    """Chan et al.: lowest q-th percentile of one gene (ties in random order) -> 0, each with probability q / 100."""
    v = np.asarray(values, float).copy()
    if q == 0:
        return v
    order = np.lexsort((rng.random(len(v)), v))                       # ascending expression, random order among ties
    low = order[: int(np.floor(q / 100 * len(v)))]
    v[low[rng.random(len(low)) < q / 100]] = 0
    return v


# dropout only over the MEASURED cells (user): heterogeneity_vs_regulation = the 2N cells of the N twin pairs scored, separately for each N;
# v1 dropped out over the replicate's 12,000 cells (kept as score_dropout_v1_allcells.py.bak)
def figure2_rows(rep, q, n_twins):
    """Same loop as heterogeneity_vs_regulation's analyse_replicate (same scenario data, fixed twin-pair order, twin_stats with the figure's variance), with
    dropout applied to the 2N measured cells of each N (each gene separately). N <= 6000 only."""
    rows = []
    for index, (name, kind, source) in enumerate(fig2.SCENARIOS):
        data = fig2.scenario_data(SIM_DIR, kind, source, rep, index)
        order = np.random.RandomState(rep * 100 + index + 12345).permutation(fig2.N_CLONES)
        for n in n_twins:
            assert n <= fig2.N_CLONES, "N > 6000 stacks a second replicate (another dataset); not done here"
            chosen = order[:n]
            rng = np.random.default_rng([q, index, rep, n])
            x, y = (dropout(data[g][chosen].ravel(), q, rng).reshape(n, 2) for g in fig2.GENES)
            stats = fig2.twin_stats(x, y, variance=fig2.VARIANCE, warn=False)
            rows.append(dict(scenario=name, rep=rep, N=n, **stats, q=q, zero_x=100 * float((x == 0).mean()), zero_y=100 * float((y == 0).mean())))
    return rows

ORIGINAL_MERGED_TABLE = fig3.merged_table
FIG3_SPLIT = (1, 1, 2)                                                 # the final causal_direction_inference run
N_MEASURED = {}
FIG3_SCENARIOS = list(fig3.SCENARIOS)


def measured_cells(table, time_points, split, seed):
    """Row masks of the cells MEASURED at t_a and at t_b in the package's design (same rng calls as sample_cells_once):
    t_a: both sisters of the twin pairs at t_a + the t_a sister of every cross clone; t_b: both sisters of the twin pairs at t_b + the other
    sister of every cross clone. Cells of other clones / sisters are never used at that time point."""
    t_a, t_b = time_points
    clones_a = set(table.loc[table.time_step == t_a, "clone_id"])
    clones_b = set(table.loc[table.time_step == t_b, "clone_id"])
    rng = np.random.RandomState(seed)
    twins_a, twins_b, cross = split_clones(sorted(clones_a & clones_b), split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    clone, sister, time = table["clone_id"].to_numpy(), table["replicate"].to_numpy(), table["time_step"].to_numpy()
    cross_sister_a = pd.Series(sister_a, index=cross).reindex(clone).to_numpy()          # NaN for clones not in the cross group
    in_a, in_b = np.isin(clone, twins_a), np.isin(clone, twins_b)
    mask_a = (time == t_a) & (in_a | (sister == cross_sister_a))
    mask_b = (time == t_b) & (in_b | (sister == 3 - cross_sister_a))
    return mask_a, mask_b


def merged_table_with_dropout(sim_dir, scenario, p, time_points):
    """causal_direction_inference's merged_table (a copy of the stored system), then dropout over the cells MEASURED at each time point (12,000 at 1 h,
    12,000 at 20 h; each gene separately). Unmeasured cells are left as they are (no statistic uses them)."""
    table = ORIGINAL_MERGED_TABLE(sim_dir, scenario, p, time_points)
    table[fig3.GENES] = table[fig3.GENES].astype(float)
    masks = measured_cells(table, time_points, FIG3_SPLIT, 101010 + p)                   # the seed of merged_replicates_12k.one
    rng = np.random.default_rng([3, Q, FIG3_SCENARIOS.index(scenario), p])
    for mask in masks:
        for g in fig3.GENES:
            table.loc[mask, g] = dropout(table.loc[mask, g].to_numpy(), Q, rng)
    N_MEASURED[("fig3", scenario, p)] = tuple(int(m.sum()) for m in masks)
    ZEROS[("fig3", scenario, p)] = tuple(100 * float((table.loc[masks[1], g] == 0).mean()) for g in fig3.GENES)
    return table


fig3.merged_table = merged_table_with_dropout                          # one() reads its system through this name


def score_fig3(job):
    """Score one causal_direction_inference job (dropout level q, scenario, parameters) with the dropout of that q; returns the z-score row and the directed rows."""
    q, scenario, p, time_points, split = job
    global Q
    Q = q
    z, d = fig3.one((FIG3_SIM_DIR, scenario, p, time_points, split, 0, 2))   # no bootstrap, 2 permutations (as the final run)
    z.insert(2, "q", q)
    z["zero_x_tb"], z["zero_y_tb"] = ZEROS[("fig3", scenario, p)]
    z["n_measured_ta"], z["n_measured_tb"] = N_MEASURED[("fig3", scenario, p)]
    d["q"] = q
    return z, d


def check_fig3_q0(table):
    """Stop unless the q = 0 rows of the causal_direction_inference table reproduce the shipped table (max |difference| < 1e-9)."""
    shipped = pd.read_csv(FIG3_SHIPPED)
    mine = table[table.q == 0].merge(shipped, on=["scenario", "rep", "gene_x", "gene_y"], suffixes=("", "_shipped"))
    if len(mine) != (table.q == 0).sum():
        raise SystemExit(f"causal_direction_inference q = 0: {len(mine)} of {(table.q == 0).sum()} rows found in the shipped table")
    worst = max(float(np.nanmax(np.abs(mine[c] - mine[f"{c}_shipped"]))) for c in FIG3_Z)
    if not worst < 1e-9:
        raise SystemExit(f"causal_direction_inference q = 0 does not reproduce the shipped table (max |difference| {worst:.2e})")
    print(f"check: causal_direction_inference q = 0 reproduces the shipped table ({len(mine)} rows, max |difference| {worst:.1e})", flush=True)


def summarise_fig3(table):
    """Per scenario and q: median of every z-score, fraction significant, and fraction of systems in each inference scenario (causal_direction_inference)."""
    rows = []
    for (scenario, q), g in table.groupby(["scenario", "q"], sort=False):
        row = dict(scenario=scenario, q=q, n_systems=len(g), zero_x_tb=g.zero_x_tb.median(), zero_y_tb=g.zero_y_tb.median())
        for c in FIG3_Z:
            row[f"median_{c}"] = g[c].median()
            row[f"frac_{c}_sig"] = float((g[c].abs() > FIG3_THRESHOLDS[c]).mean()) if not c.startswith("z_rho_dag_minus_rho_s") else float((g[c] > 1.96).mean())
        for k in (1, 2, 3, 4):
            row[f"frac_scenario_tb_{k}"] = float((g.inference_scenario_tb == k).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def score(job):
    """Score one heterogeneity_vs_regulation job (q, replicate, number of twin pairs)."""
    q, rep, n_twins = job
    return figure2_rows(rep, q, n_twins)


def check_q0(table):
    """Stop unless the q = 0 rows of the heterogeneity_vs_regulation table reproduce the shipped table (max |difference| < 1e-9)."""
    shipped = pd.read_csv(SHIPPED).rename(columns={"S": "rho", "r_delta": "rho_Delta"})   # tables written before these renames
    mine = table[table.q == 0].merge(shipped, on=["scenario", "rep", "N"], suffixes=("", "_shipped"))
    if len(mine) != (table.q == 0).sum():
        raise SystemExit(f"q = 0: {len(mine)} of {(table.q == 0).sum()} rows found in the shipped table")
    worst = max(float(np.nanmax(np.abs(mine[c] - mine[f"{c}_shipped"]))) for c in Z_COLUMNS + ["rho", "rho_s", "rho_Delta"])
    if not worst < 1e-9:
        raise SystemExit(f"q = 0 does not reproduce the shipped heterogeneity_vs_regulation table (max |difference| {worst:.2e})")
    print(f"check: q = 0 reproduces the shipped heterogeneity_vs_regulation table ({len(mine)} rows, max |difference| {worst:.1e})", flush=True)


def summarise(table):
    """Per scenario, q and N: median of every z-score, fraction significant, and fraction of systems in each inference scenario (heterogeneity_vs_regulation)."""
    rows = []
    for (scenario, q, n), g in table.groupby(["scenario", "q", "N"], sort=False):
        row = dict(scenario=scenario, q=q, N=n, n_replicates=len(g), zero_x=g.zero_x.median(), zero_y=g.zero_y.median())
        for c in Z_COLUMNS:
            row[f"median_{c}"] = g[c].median()
            row[f"frac_{c}_sig"] = float((g[c].abs() > THRESHOLDS[c]).mean())
        for k in (1, 2, 3, 4):
            row[f"frac_scenario_{k}"] = float((g.inference_scenario == k).mean())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent
    settings_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "dropout_settings.json"
    settings = json.loads(settings_path.read_text())
    reps = list(range(settings["reps"][0], settings["reps"][1] + 1))
    out_dir = settings["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    if 2 in settings["figures"]:
        # read every needed system once (the heterogeneity_vs_regulation loader), before the workers start (fork shares fig2.SYSTEMS)
        archives = sorted({fig2.archive_name(kind, c) for _, kind, source in fig2.SCENARIOS for c in source})
        load_jobs = [(os.path.join(SIM_DIR, fig2.MERGED_FOLDER, f"{name}.tar.gz"), set(reps)) for name in archives]
        with mp.Pool(min(settings["jobs"], len(load_jobs))) as pool:
            fig2.SYSTEMS.update(pool.map(fig2.load_merged_archive, load_jobs, chunksize=1))
        print(f"heterogeneity_vs_regulation: read {len(reps)} systems from each of {len(archives)} archives", flush=True)
        jobs = [(q, rep, settings["n_twins"]) for q in settings["q"] for rep in reps]
        with mp.Pool(settings["jobs"]) as pool:
            results = pool.map(score, jobs, chunksize=1)
        table = pd.DataFrame([row for rows in results for row in rows])
        table["inference_scenario"] = classify_inference_scenario(table.z_rho, table.z_rho_s, table.z_rho_Delta, correction="none",
                                                                  p_rho_Delta=table.p_rho_Delta)
        if 0 in settings["q"]:
            check_q0(table)
        table.to_csv(os.path.join(out_dir, "fig2_dropout.csv"), index=False)
        summary = summarise(table)
        summary.to_csv(os.path.join(out_dir, "fig2_dropout_summary.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(summary[summary.N == 3000].round(3).to_string(index=False))
        fig2.SYSTEMS.clear()
    if 3 in settings["figures"]:
        time_points, split = [1, 20], list(FIG3_SPLIT)                           # the final causal_direction_inference run
        with mp.Pool(min(settings["jobs"], len(FIG3_SCENARIOS))) as pool:
            fig3.SYSTEMS.update(pool.map(fig3.load_merged_systems, [(FIG3_SIM_DIR, s, set(reps), time_points) for s in FIG3_SCENARIOS], chunksize=1))
        print(f"causal_direction_inference: read {len(reps)} systems of each of {len(FIG3_SCENARIOS)} scenarios", flush=True)
        jobs = [(q, s, p, time_points, split) for q in settings["q"] for p in reps for s in FIG3_SCENARIOS]
        with mp.Pool(settings["jobs"]) as pool:
            results = pool.map(score_fig3, jobs, chunksize=1)
        z3 = pd.concat([r[0] for r in results], ignore_index=True)
        d3 = pd.DataFrame([r[1] for r in results])
        if 0 in settings["q"]:
            check_fig3_q0(z3)
        z3.to_csv(os.path.join(out_dir, "fig3_dropout.csv"), index=False)
        d3.to_csv(os.path.join(out_dir, "fig3_directed_dropout.csv"), index=False)
        summary3 = summarise_fig3(z3)
        summary3.to_csv(os.path.join(out_dir, "fig3_dropout_summary.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(summary3.round(3).to_string(index=False))
    print(f"wrote {out_dir}")
