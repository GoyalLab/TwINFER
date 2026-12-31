"""Dropout (Chan et al. / BEELINE procedure) on the heterogeneity_vs_regulation and causal_direction_inference simulations: score them after inducing dropouts and see how the
z-scores shift (heterogeneity_vs_regulation: z_rho, z_rho_s, z_rho_Delta at 20 h; causal_direction_inference: the same at 20 h plus z_rho_dag of the twin cross-correlation).

Dropout  : for every gene and every dataset = the cells MEASURED (heterogeneity_vs_regulation: the 2N cells of the N twin pairs scored at 20 h, separately for
           each N, for two states after the low / high k_on mixing; causal_direction_inference: the 12,000 cells measured at 1 h (both sisters of the 3000 twin
           pairs at 1 h + one sister of each of the 6000 cross clones) and, separately, the 12,000 measured at 20 h; the sisters are measured
           independently), the cells are sorted by the gene's expression (ties in
           random order) and each cell in the lowest q-th percentile is set to 0 with probability q / 100 (Chan et al.; BEELINE used q = 50, 70).
           A gene that is already 0 in at least q % of the cells does not change.
Scoring  : the final heterogeneity_vs_regulation analysis (heterogeneity_vs_regulation/analysis_code/twin_coexpression_decomposition_z_scores.py, imported unchanged):
           its scenario_data and twin_stats with the same loop as analyse_replicate (same replicates, fixed twin-pair order, variance "exact");
           the loop is repeated here because the dropout depends on N (the measured cells). N = 12,000 is left out (it adds the second half of the clones of a replicate).
           The inference scenario is added with the package's classify_inference_scenario (correction "none", thresholds 1.96 / 1.96 / 1.96,
           p_rho_Delta), as the package assigns it.
           causal_direction_inference: causal_direction_inference/analysis_code/score_causal_scenarios.py, imported unchanged (one: infer_with_twinfer with the
           1 : 1 : 2 split and seed 101010 + replicate, variance "exact"); this script replaces replicate_table by the dropped-out
           replicate. Six scenarios, replicates as in settings (the final run: 0-99).
Seeds    : numpy default_rng([q, scenario index, replicate, N]) (heterogeneity_vs_regulation) and default_rng([3, q, scenario index, replicate]) (causal_direction_inference).
Check    : q = 0 must reproduce the stored tables (heterogeneity_vs_regulation: final_figure_data/heterogeneity_vs_regulation/analysis_data/
           twin_coexpression_decomposition_z_scores.csv, every scenario, replicate and N; causal_direction_inference: final_figure_data/causal_direction_inference/
           analysis_data/twin_cross_correlation_z_scores.csv); the script stops if it does not.
Settings : a json file (default dropout_settings.json next to this script; another path as the only argument): q values, replicates, N, jobs,
           output folder.
Outputs  : <out_dir>/heterogeneity_dropout.csv       the columns of the heterogeneity_vs_regulation table + q, zero_x, zero_y (% zeros of each gene in the replicate's
                                            12,000 cells after dropout), inference_scenario
           <out_dir>/heterogeneity_dropout_summary.csv  per scenario, q and N: median z, fraction |z| > threshold, fraction of each inference scenario,
                                            median % zeros
           <out_dir>/causal_direction_dropout.csv       the columns of the causal_direction_inference table + q, zero_x_t2, zero_y_t2 (% zeros at 20 h after dropout)
           <out_dir>/causal_direction_dropout_summary.csv  per scenario and q: median z and fraction |z| > threshold (20 h twin statistics, z_rho_dag),
                                            fraction of each inference scenario at 20 h, median % zeros
Requires : numpy, pandas, the twinfer package (twinfer-code environment).
Runtime  : reading the archives (6 + 6, 100 replicates each) dominates: ~10-20 min; scoring a few minutes on 32 cores.
Usage    : python3 score_dropout.py [settings.json]
"""
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np
import pandas as pd

PROJECT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
REPO = os.environ.get("TWINFER_CODE_ROOT") or os.path.join(PROJECT, "code", "TwINFER")        # the repository (set by env.sh)
PA = os.path.join(REPO, "paper_analysis")
sys.path.insert(0, os.path.join(PA, "heterogeneity_vs_regulation", "analysis_code"))
sys.path.insert(0, os.path.join(PA, "causal_direction_inference", "analysis_code"))
sys.path.append(PA)
from simulate_and_compress import read_settings
import twin_coexpression_decomposition_z_scores as heterogeneity     # heterogeneity_vs_regulation
import score_causal_scenarios as causal_direction     # causal_direction_inference
from twinfer.inference.coexpression_decomposition_z_scores import classify_inference_scenario
from twinfer.simulation.sample_cells import split_clones

HETEROGENEITY_DIR = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation")
SIM_DIR = os.path.join(HETEROGENEITY_DIR, "simulation_data")
STORED = os.path.join(HETEROGENEITY_DIR, "analysis_data", "twin_coexpression_decomposition_z_scores.csv")
CAUSAL_DIRECTION_DIR = os.path.join(PROJECT, "final_figure_data", "causal_direction_inference")
CAUSAL_DIRECTION_SIM_DIR = os.path.join(CAUSAL_DIRECTION_DIR, "simulation_data")
CAUSAL_DIRECTION_STORED = os.path.join(CAUSAL_DIRECTION_DIR, "analysis_data", "twin_cross_correlation_z_scores.csv")
CAUSAL_DIRECTION_Z = ["z_rho_t2", "z_rho_s_t2", "z_rho_Delta_t2", "z_rho_dag_xy", "z_rho_dag_yx"]
CAUSAL_DIRECTION_THRESHOLDS = {"z_rho_t2": 1.96, "z_rho_s_t2": 1.96, "z_rho_Delta_t2": 1.96, "z_rho_dag_xy": 1.96, "z_rho_dag_yx": 1.96}
Z_COLUMNS = ["z_rho", "z_rho_s", "z_rho_Delta"]
THRESHOLDS = {"z_rho": 1.96, "z_rho_s": 1.96, "z_rho_Delta": 1.96}  # the package's classification thresholds
Q = 0                                                                  # set in each worker before scoring
ZEROS = {}                                                             # (scenario index, replicate) -> (% zeros x, % zeros y), per worker


def dropout(values, q, rng):
    """Chan et al.: lowest q-th percentile of one gene (ties in random order) -> 0, each with probability q / 100."""
    v = np.asarray(values, float).copy()
    if q == 0:
        return v
    order = np.lexsort((rng.random(len(v)), v))                       # ascending expression, random order among ties
    low = order[: int(np.floor(q / 100 * len(v)))]
    v[low[rng.random(len(low)) < q / 100]] = 0
    return v


# dropout only over the MEASURED cells: heterogeneity_vs_regulation = the 2N cells of the N twin pairs scored, separately for each N
def heterogeneity_rows(replicate, q, n_twins):
    """Same loop as heterogeneity_vs_regulation's analyse_replicate (same scenario data, fixed twin-pair order, twin_stats with the figure's variance), with
    dropout applied to the 2N measured cells of each N (each gene separately). N <= 6000 only."""
    rows = []
    for index, (name, kind, source) in enumerate(heterogeneity.SCENARIOS):
        data = heterogeneity.scenario_data(kind, source, replicate, 0, index)
        order = np.random.RandomState(replicate * 100 + index + 12345).permutation(heterogeneity.N_CLONES)
        for n in n_twins:
            assert n <= heterogeneity.N_CLONES, "N > 6000 adds the second half of the clones; not done here"
            chosen = order[:n]
            rng = np.random.default_rng([q, index, replicate, n])
            x, y = (dropout(data[g][chosen].ravel(), q, rng).reshape(n, 2) for g in heterogeneity.GENES)
            stats = {k: v for k, v in heterogeneity.twin_stats(x, y, variance=heterogeneity.VARIANCE).items() if k not in ("n_eff", "n_shuffles_used")}
            rows.append(dict(scenario=name, replicate=replicate, N=n, **stats, q=q, zero_x=100 * float((x == 0).mean()), zero_y=100 * float((y == 0).mean())))
    return rows

ORIGINAL_REPLICATE_TABLE = causal_direction.replicate_table
CAUSAL_DIRECTION_SPLIT = (1, 1, 2)                                                 # the final causal_direction_inference run
N_MEASURED = {}
CAUSAL_DIRECTION_SCENARIOS = list(causal_direction.SCENARIOS)


def measured_cells(table, time_points, split, seed):
    """Row masks of the cells MEASURED at t1 and at t2 in the package's design (same rng calls as sample_cells_once):
    t1: both sisters of the twin pairs at t1 + the t1 sister of every cross clone; t2: both sisters of the twin pairs at t2 + the other
    sister of every cross clone. Cells of other clones / sisters are never used at that time point."""
    t1, t2 = time_points
    clones_t1 = set(table.loc[table.time_step == t1, "clone_id"])
    clones_t2 = set(table.loc[table.time_step == t2, "clone_id"])
    rng = np.random.RandomState(seed)
    twins_t1, twins_t2, cross = split_clones(sorted(clones_t1 & clones_t2), split, rng)
    sister_t1 = rng.randint(1, 3, len(cross))
    clone, sister, time = table["clone_id"].to_numpy(), table["replicate"].to_numpy(), table["time_step"].to_numpy()
    cross_sister_t1 = pd.Series(sister_t1, index=cross).reindex(clone).to_numpy()          # NaN for clones not in the cross group
    in_t1, in_t2 = np.isin(clone, twins_t1), np.isin(clone, twins_t2)
    mask_t1 = (time == t1) & (in_t1 | (sister == cross_sister_t1))
    mask_t2 = (time == t2) & (in_t2 | (sister == 3 - cross_sister_t1))
    return mask_t1, mask_t2


def replicate_table_with_dropout(scenario, p):
    """causal_direction_inference's replicate_table (a copy of the stored replicate), then dropout over the cells MEASURED at each time point (12,000 at 1 h,
    12,000 at 20 h; each gene separately). Unmeasured cells are left as they are (no statistic uses them)."""
    table = ORIGINAL_REPLICATE_TABLE(scenario, p)
    time_points = sorted(table["time_step"].unique())                  # the two scored time points
    table[causal_direction.GENES] = table[causal_direction.GENES].astype(float)
    masks = measured_cells(table, time_points, CAUSAL_DIRECTION_SPLIT, 101010 + p)                   # the seed of score_causal_scenarios.one
    rng = np.random.default_rng([3, Q, CAUSAL_DIRECTION_SCENARIOS.index(scenario), p])
    for mask in masks:
        for g in causal_direction.GENES:
            table.loc[mask, g] = dropout(table.loc[mask, g].to_numpy(), Q, rng)
    N_MEASURED[("causal_direction", scenario, p)] = tuple(int(m.sum()) for m in masks)
    ZEROS[("causal_direction", scenario, p)] = tuple(100 * float((table.loc[masks[1], g] == 0).mean()) for g in causal_direction.GENES)
    return table


causal_direction.replicate_table = replicate_table_with_dropout                          # one() reads its replicate through this name


def score_causal_direction(job):
    """Score one causal_direction_inference job (dropout level q, scenario, parameters) with the dropout of that q; returns the z-score row."""
    q, scenario, p, time_points, split = job
    global Q
    Q = q
    z = causal_direction.one((CAUSAL_DIRECTION_SIM_DIR, scenario, p, time_points, split))
    z.insert(2, "q", q)
    z["zero_x_t2"], z["zero_y_t2"] = ZEROS[("causal_direction", scenario, p)]
    z["n_measured_t1"], z["n_measured_t2"] = N_MEASURED[("causal_direction", scenario, p)]
    return z


def check_causal_direction_q0(table):
    """Stop unless the q = 0 rows of the causal_direction_inference table reproduce the stored table (max |difference| < 1e-9)."""
    stored = pd.read_csv(CAUSAL_DIRECTION_STORED)
    mine = table[table.q == 0].merge(stored, on=["scenario", "replicate", "gene_x", "gene_y"], suffixes=("", "_stored"))
    if len(mine) != (table.q == 0).sum():
        raise SystemExit(f"causal_direction_inference q = 0: {len(mine)} of {(table.q == 0).sum()} rows found in the stored table")
    worst = max(float(np.nanmax(np.abs(mine[c] - mine[f"{c}_stored"]))) for c in CAUSAL_DIRECTION_Z)
    if not worst < 1e-9:
        raise SystemExit(f"causal_direction_inference q = 0 does not reproduce the stored table (max |difference| {worst:.2e})")
    print(f"check: causal_direction_inference q = 0 reproduces the stored table ({len(mine)} rows, max |difference| {worst:.1e})", flush=True)


def summarise_causal_direction(table):
    """Per scenario and q: median of every z-score, fraction significant, and fraction of replicates in each inference scenario (causal_direction_inference)."""
    rows = []
    for (scenario, q), g in table.groupby(["scenario", "q"], sort=False):
        row = dict(scenario=scenario, q=q, n_replicates=len(g), zero_x_t2=g.zero_x_t2.median(), zero_y_t2=g.zero_y_t2.median())
        for c in CAUSAL_DIRECTION_Z:
            row[f"median_{c}"] = g[c].median()
            row[f"frac_{c}_sig"] = float((g[c].abs() > CAUSAL_DIRECTION_THRESHOLDS[c]).mean())
        for k in (1, 2, 3, 4):
            row[f"frac_scenario_t2_{k}"] = float((g.inference_scenario_t2 == k).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def score(job):
    """Score one heterogeneity_vs_regulation job (q, replicate, number of twin pairs)."""
    q, replicate, n_twins = job
    return heterogeneity_rows(replicate, q, n_twins)


def check_q0(table):
    """Stop unless the q = 0 rows of the heterogeneity_vs_regulation table reproduce the stored table (max |difference| < 1e-9)."""
    stored = pd.read_csv(STORED).rename(columns={"S": "rho", "r_delta": "rho_Delta"})   # also reads tables with the column names S and r_delta
    mine = table[table.q == 0].merge(stored, on=["scenario", "replicate", "N"], suffixes=("", "_stored"))
    if len(mine) != (table.q == 0).sum():
        raise SystemExit(f"q = 0: {len(mine)} of {(table.q == 0).sum()} rows found in the stored table")
    worst = max(float(np.nanmax(np.abs(mine[c] - mine[f"{c}_stored"]))) for c in Z_COLUMNS + ["rho", "rho_s", "rho_Delta"])
    if not worst < 1e-9:
        raise SystemExit(f"q = 0 does not reproduce the stored heterogeneity_vs_regulation table (max |difference| {worst:.2e})")
    print(f"check: q = 0 reproduces the stored heterogeneity_vs_regulation table ({len(mine)} rows, max |difference| {worst:.1e})", flush=True)


def summarise(table):
    """Per scenario, q and N: median of every z-score, fraction significant, and fraction of replicates in each inference scenario (heterogeneity_vs_regulation)."""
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
    settings = read_settings(settings_path, ["out_dir"])
    replicates = list(range(settings["replicates"][0], settings["replicates"][1] + 1))
    out_dir = settings["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    if 2 in settings["figures"]:
        # read every needed replicate once (the heterogeneity_vs_regulation loader), before the workers start (fork shares heterogeneity.REPLICATES)
        archives = sorted({c for _, _, source in heterogeneity.SCENARIOS for c in source})
        load_jobs = [(os.path.join(SIM_DIR, f"{name}.tar.gz"), set(replicates)) for name in archives]
        with mp.Pool(min(settings["jobs"], len(load_jobs))) as pool:
            heterogeneity.REPLICATES.update(pool.map(heterogeneity.load_archive, load_jobs, chunksize=1))
        print(f"heterogeneity_vs_regulation: read {len(replicates)} replicates from each of {len(archives)} archives", flush=True)
        jobs = [(q, replicate, settings["n_twins"]) for q in settings["q"] for replicate in replicates]
        with mp.Pool(settings["jobs"]) as pool:
            results = pool.map(score, jobs, chunksize=1)
        table = pd.DataFrame([row for rows in results for row in rows])
        table["inference_scenario"] = classify_inference_scenario(table.z_rho, table.z_rho_s, table.z_rho_Delta, correction="none",
                                                                  p_rho_Delta=table.p_rho_Delta)
        if 0 in settings["q"]:
            check_q0(table)
        table.to_csv(os.path.join(out_dir, "heterogeneity_dropout.csv"), index=False)
        summary = summarise(table)
        summary.to_csv(os.path.join(out_dir, "heterogeneity_dropout_summary.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(summary[summary.N == 3000].round(3).to_string(index=False))
        heterogeneity.REPLICATES.clear()
    if 3 in settings["figures"]:
        time_points, split = [1, 20], list(CAUSAL_DIRECTION_SPLIT)                           # the final causal_direction_inference run
        with mp.Pool(min(settings["jobs"], len(CAUSAL_DIRECTION_SCENARIOS))) as pool:
            causal_direction.REPLICATES.update(pool.map(causal_direction.load_replicates, [(CAUSAL_DIRECTION_SIM_DIR, s, set(replicates), time_points) for s in CAUSAL_DIRECTION_SCENARIOS], chunksize=1))
        print(f"causal_direction_inference: read {len(replicates)} replicates of each of {len(CAUSAL_DIRECTION_SCENARIOS)} scenarios", flush=True)
        jobs = [(q, s, p, time_points, split) for q in settings["q"] for p in replicates for s in CAUSAL_DIRECTION_SCENARIOS]
        with mp.Pool(settings["jobs"]) as pool:
            results = pool.map(score_causal_direction, jobs, chunksize=1)
        z3 = pd.concat(results, ignore_index=True)
        if 0 in settings["q"]:
            check_causal_direction_q0(z3)
        z3.to_csv(os.path.join(out_dir, "causal_direction_dropout.csv"), index=False)
        summary3 = summarise_causal_direction(z3)
        summary3.to_csv(os.path.join(out_dir, "causal_direction_dropout_summary.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(summary3.round(3).to_string(index=False))
    print(f"wrote {out_dir}")
