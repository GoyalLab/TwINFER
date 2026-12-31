"""Numerical nulls of the five TwINFER correlations, next to the analytical null SD of each (extended figure: null distributions).

Figure   : extended_figures / null_distribution_plots (histograms of the numerical null with the analytical normal curve on top).
Purpose  : check that the analytical standard deviations used by the package (variance="exact", the default) describe the
           numerical nulls. For each scenario and statistic the data are resampled n_draws times, the statistic is recomputed from the
           resampled values each time (re-ranked, exactly as the package does), and the draws are saved with the package's sigma.
rho, rho_s, rho_Delta use the four heterogeneity_vs_regulation scenarios (inference scenarios 1-4); the causal_direction_inference replicates give only the
           twin cross-correlations.

Data
  twin statistics (settings "twin_statistics"): heterogeneity_vs_regulation. One replicate per scenario, read from
           final_figure_data/heterogeneity_vs_regulation/simulation_data/<config>.tar.gz with that figure's own loader
           (twin_coexpression_decomposition_z_scores.scenario_data, same two-state mixing and seeds); the first n_twins twin pairs of its fixed
           random order at 20 h, exactly the cells of the N = n_twins row of analysis_data/twin_coexpression_decomposition_z_scores.csv.
  twin cross-correlation (settings "twin_cross_correlation"): causal_direction_inference, 12,000-clone replicates
           final_figure_data/causal_direction_inference/simulation_data/<scenario>.tar.gz; time points 1 h and 20 h, split 1 : 1 : 2
           with seed 101010 + replicate as in score_causal_scenarios.py: the 6000 cross clones (one sister at 1 h, the other at 20 h).
  Gene X = gene_1_mRNA, gene Y = gene_2_mRNA.
Statistics (Spearman) and their nulls:
  rho           S, correlation of X and Y over all twin cells          null: clone re-pairing (Y's twin pairs are permuted among the clones,
                                                                              both sisters move together)          sigma = package sigma_rho
  rho_s         twin-shared (cross-sister) correlation                  null: constrained bootstrap of intact pairs   sigma = package sigma_rho_s
  rho_Delta     correlation of the sister differences                   null: within-clone shuffle (Y's two sisters are swapped
                                                                              independently with probability 1/2)       sigma = exact sigma_rho_Delta
  rho_dag_xy  X(1 h) vs Y(20 h) in the cross group                    null: cross-group re-pairing (the 20 h cells are permuted
  rho_dag_yx  Y(1 h) vs X(20 h) in the cross group                          against the 1 h cells)               sigma = sigma_rho_dag = 1 / sqrt(N_cross - 1)
  sigma is the package value for the observed data (twin_stats / infer_with_twinfer, variance="exact").
  rho_s_null="constrained_bootstrap" targets (0, f*S, h_x, h_y) with f=1 whenever the full fit succeeds.
  "pair_permutation" permutes the pairs and so also disrupts S. The other statistics do not depend on this setting.
  z_analytical = observed / sigma;  z_shuffle = (observed - mean of the draws) / SD of the draws. Both are for the plotted statistic
  itself (the package's z_rho_s also multiplies by sign(S)).
Check    : the statistics are recomputed by this script's own functions and compared with the package (twin_stats / infer_with_twinfer on the
           observed data, twin_stats(variance="normal_approximation") on the first n_checked_against_package draws of each kind) and, for the twin
           statistics, with the heterogeneity_vs_regulation table; the script stops if any difference exceeds 1e-10.

Inputs   : analysis_code/null_settings.json.
Outputs  : final_figure_data/extended_figures/null_distribution_plots/analysis_data/
             null_shuffle_draws.csv   scenario, statistic, draw, value   (n_draws rows per scenario x statistic)
             null_summary.csv         scenario, figure, replicate, statistic, observed, sigma_analytical, z_analytical, null_mean, null_sd,
                                      z_shuffle, sd_ratio (shuffle SD / sigma), fraction of draws beyond +-1.96 sigma, N, n_draws,
                                      median of the observed value over the 100 replicates of the figure
Requires : numpy, pandas, scipy, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : ~5-10 min on 3 cores (reading the archives up to the chosen replicate dominates).
Usage    : python3 shuffle_nulls.py
"""
import json
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from twinfer.inference.numerical_z_scores import bootstrap_rho_s
from twinfer.inference.analytical_z_scores import average_rank, twin_stats
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once, split_clones

HERE = pathlib.Path(__file__).resolve().parent
PAPER_ANALYSIS = HERE.parents[2]
sys.path.insert(0, str(PAPER_ANALYSIS / "causal_direction_inference" / "analysis_code"))
sys.path.insert(0, str(PAPER_ANALYSIS / "heterogeneity_vs_regulation" / "analysis_code"))
import twin_coexpression_decomposition_z_scores as heterogeneity     # heterogeneity_vs_regulation loader of the twin pairs
from twin_cross_correlation_z_scores import GENES, load_replicates     # causal_direction_inference reader of the replicates

PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
HETEROGENEITY_DIR = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation")
CAUSAL_DIRECTION_DIR = os.path.join(PROJECT, "final_figure_data", "causal_direction_inference")
HETEROGENEITY_TABLE = os.path.join(HETEROGENEITY_DIR, "analysis_data", "twin_coexpression_decomposition_z_scores.csv")
CAUSAL_DIRECTION_TABLE = os.path.join(CAUSAL_DIRECTION_DIR, "analysis_data", "twin_cross_correlation_z_scores.csv")
OUT_DIR = os.path.join(PROJECT, "final_figure_data", "extended_figures", "null_distribution_plots", "analysis_data")
TWIN_STATISTICS = ["rho", "rho_s", "rho_Delta"]
CROSS_STATISTICS = ["rho_dag_xy", "rho_dag_yx"]
# statistic -> (observed, sigma) columns of twin_stats (heterogeneity_vs_regulation table) and of infer_with_twinfer (causal_direction_inference table)
TWIN_COLUMNS = {"rho": ("rho", "sigma_rho"), "rho_s": ("rho_s", "sigma_rho_s"), "rho_Delta": ("rho_Delta", "sigma_rho_Delta")}
CROSS_COLUMNS = {"rho_dag_xy": ("rho_dag_xy", "sigma_rho_dag_xy"), "rho_dag_yx": ("rho_dag_yx", "sigma_rho_dag_yx")}
TOLERANCE = 1e-10


def twin_correlations(x, y):
    """S, rho_s and rho_Delta of twin pairs x, y (arrays (N, 2)), ranks over all 2N cells as in twin_stats."""
    n = len(x)
    rx = average_rank(x.ravel()).reshape(n, 2)
    ry = average_rank(y.ravel()).reshape(n, 2)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    norm = np.sqrt((rx ** 2).mean() * (ry ** 2).mean())
    S = ((rx[:, 0] * ry[:, 0] + rx[:, 1] * ry[:, 1]) / 2).mean() / norm
    rho_s = ((rx[:, 0] * ry[:, 1] + rx[:, 1] * ry[:, 0]) / 2).mean() / norm
    dx, dy = rx[:, 0] - rx[:, 1], ry[:, 0] - ry[:, 1]
    rho_Delta = (dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum())
    return S, rho_s, rho_Delta


def spearman(u, v):
    """Spearman correlation (average ranks), as the package's twin cross-correlation."""
    ru, rv = average_rank(u), average_rank(v)
    ru, rv = ru - ru.mean(), rv - rv.mean()
    return (ru * rv).sum() / np.sqrt((ru ** 2).sum() * (rv ** 2).sum())


def check(name, mine, reference):
    """Return max |mine - reference|; stop the run if it exceeds TOLERANCE."""
    diff = np.max(np.abs(np.asarray(mine, float) - np.asarray(reference, float)))
    if not diff <= TOLERANCE:
        raise SystemExit(f"check failed for {name}: max |difference| = {diff:.3e}")
    return diff


def summary_rows(scenario, figure, replicate, observed, sigmas, draws, n_units):
    """One summary row per statistic: observed value, analytical sigma and z, mean and SD of the null draws, numerical z, SD ratio and fraction of draws beyond 1.96 sigma."""
    rows = []
    for s, d in draws.items():
        sd = d.std(ddof=1)
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"{scenario}: cannot standardize {s} with null SD {sd}")
        rows.append(dict(scenario=scenario, figure=figure, replicate=replicate, statistic=s, observed=observed[s], sigma_analytical=sigmas[s],
                         z_analytical=observed[s] / sigmas[s], null_mean=d.mean(), null_sd=sd, z_shuffle=(observed[s] - d.mean()) / sd,
                         sd_ratio=sd / sigmas[s], frac_beyond_1p96_sigma=np.mean(np.abs(d) > 1.96 * sigmas[s]), N=n_units, n_draws=len(d)))
    return rows


def long_draws(scenario, draws):
    """The shuffle draws of a scenario as a long table (scenario, statistic, draw, value)."""
    return pd.concat([pd.DataFrame(dict(scenario=scenario, statistic=s, draw=np.arange(len(d)), value=d)) for s, d in draws.items()])


# ---------------------------------------------------------------- heterogeneity_vs_regulation: rho, rho_s, rho_Delta
def twin_draws(x_tw, y_tw, settings):
    """Numerical nulls for one gene pair. The random draws are made in a fixed order, so a seed always gives the same nulls."""
    n_twins = len(x_tw)
    method = settings["twin_statistics"].get("rho_s_null", "constrained_bootstrap")
    seed, n = settings["seed"], settings["n_draws"]
    n_check = min(n, settings["n_checked_against_package"])
    draws = {s: np.empty(n) for s in TWIN_STATISTICS}
    info = {"null_method": method}
    worst = 0.
    if method == "constrained_bootstrap":
        clone = np.repeat(np.arange(n_twins), 2)                             # one label per cell; the two sisters of a pair are neighbours
        draws["rho_s"], p, fit = bootstrap_rho_s(x_tw.ravel(), y_tw.ravel(), clone, n, seed)
        info.update(fit)
        # Independently expand the first draws and compare to the package's raw-data statistic.
        replay = np.random.default_rng(seed)
        for k in range(n_check):
            counts = replay.multinomial(n_twins, p)
            idx = np.repeat(np.arange(n_twins), counts)
            ref = twin_stats(x_tw[idx], y_tw[idx], variance="normal_approximation")
            worst = max(worst, check(f"bootstrap {k} rho_s", draws["rho_s"][k], ref["rho_s"]))
    elif method != "pair_permutation":
        raise ValueError(f"Unknown rho_s_null: {method}")

    rng = np.random.RandomState(seed)
    for k in range(n):
        y_repaired = y_tw[rng.permutation(n_twins)]
        draws["rho"][k], old_shared, _ = twin_correlations(x_tw, y_repaired)
        if method == "pair_permutation":
            draws["rho_s"][k] = old_shared
        flip = rng.rand(n_twins) < 0.5
        y_swapped = np.where(flip[:, None], y_tw[:, ::-1], y_tw)
        _, _, draws["rho_Delta"][k] = twin_correlations(x_tw, y_swapped)
        if k < n_check:
            ref_r = twin_stats(x_tw, y_repaired, variance="normal_approximation")
            ref_d = twin_stats(x_tw, y_swapped, variance="normal_approximation")
            worst = max(worst, check(f"shuffle {k} rho", draws["rho"][k], ref_r["rho"]),
                        check(f"shuffle {k} rho_Delta", draws["rho_Delta"][k], ref_d["rho_Delta"]))
            if method == "pair_permutation":
                worst = max(worst, check(f"shuffle {k} rho_s", old_shared, ref_r["rho_s"]))
    return draws, info, worst


def twin_job(job):
    """Twin-statistics job of one scenario (heterogeneity_vs_regulation replicate): score the replicate with the package, check it against the analytical values, and draw the numerical null of each statistic."""
    scenario, settings = job
    ts = settings["twin_statistics"]
    replicate, n_twins = ts["replicates"][scenario], ts["n_twins"]
    index = [name for name, _, _ in heterogeneity.SCENARIOS].index(scenario)          # the seed index of the heterogeneity_vs_regulation analysis
    _, kind, source = heterogeneity.SCENARIOS[index]
    sim_dir = os.path.join(HETEROGENEITY_DIR, "simulation_data")
    for config in source:                                                     # the needed replicates
        name, replicates = heterogeneity.load_archive((os.path.join(sim_dir, f"{config}.tar.gz"), {replicate}))
        heterogeneity.REPLICATES[name] = replicates
    data = heterogeneity.scenario_data(kind, source, replicate, 0, index)
    chosen = np.random.RandomState(replicate * 100 + index + 12345).permutation(heterogeneity.N_CLONES)[:n_twins]   # as analyse_replicate
    x_tw, y_tw = data[GENES[0]][chosen], data[GENES[1]][chosen]

    package = twin_stats(x_tw, y_tw, variance="exact")
    table = pd.read_csv(HETEROGENEITY_TABLE).rename(columns={"S": "rho", "r_delta": "rho_Delta"})   # also reads tables with the column names S and r_delta
    row = table[(table.scenario == scenario) & (table.replicate == replicate) & (table.N == n_twins)].iloc[0]
    S, rho_s, rho_D = twin_correlations(x_tw, y_tw)
    observed = {"rho": S, "rho_s": rho_s, "rho_Delta": rho_D}
    sigmas = {s: float(package[TWIN_COLUMNS[s][1]]) for s in TWIN_STATISTICS}
    worst = max(max(check(f"{scenario} observed {s}", observed[s], package[TWIN_COLUMNS[s][0]]),
                    check(f"{scenario} heterogeneity_vs_regulation table {s}", observed[s], row[TWIN_COLUMNS[s][0]]),
                    check(f"{scenario} heterogeneity_vs_regulation table sigma {s}", sigmas[s], row[TWIN_COLUMNS[s][1]])) for s in TWIN_STATISTICS)

    try:
        draws, info, draw_error = twin_draws(x_tw, y_tw, settings)
    except ValueError as exc:
        raise ValueError(f"{scenario}, replicate {replicate}: {exc}") from exc
    worst = max(worst, draw_error)
    print(f"{scenario} (heterogeneity_vs_regulation, replicate {replicate}, {n_twins} twin pairs): {settings['n_draws']} draws, "
          f"rho_s: {info['null_method']}, own functions = package / heterogeneity_vs_regulation table to {worst:.1e}", flush=True)
    median = {s: table.loc[(table.scenario == scenario) & (table.N == n_twins), TWIN_COLUMNS[s][0]].median() for s in TWIN_STATISTICS}
    rows = summary_rows(scenario, "heterogeneity_vs_regulation", replicate, observed, sigmas, draws, n_twins)
    for r in rows:
        if r["statistic"] == "rho_s":
            r.update(info)
            # Keep the plotted correlation on its original axis. Also report the
            # sign convention used by twin_stats for testing concordance with rho.
            r["z_rho_s_analytical"] = package["z_rho_s"]
            if info["null_method"] == "pair_permutation":
                r["z_rho_s_numerical"] = np.sign(S) * r["z_shuffle"]
        else:
            r["null_method"] = "pair_permutation" if r["statistic"] == "rho" else "within_pair_swap"
        r["median_observed_100_replicates"] = median[r["statistic"]]
    return long_draws(scenario, draws), rows


# ---------------------------------------------------------------- causal_direction_inference: rho_dag (both directions)
def cross_job(job):
    """Twin cross-correlation job of one scenario (causal_direction_inference replicate): score the cross group with the package, check it, and draw the shuffle null of the twin cross-correlations."""
    scenario, settings = job
    ct = settings["twin_cross_correlation"]
    replicate, time_points, split = ct["replicates"][scenario], ct["time_points"], tuple(ct["split"])
    _, replicates = load_replicates((os.path.join(CAUSAL_DIRECTION_DIR, "simulation_data"), scenario, {replicate}, time_points))
    table = replicates[replicate]
    cells = sample_cells_once(table, time_points, split=split, seed=101010 + replicate)              # every cell measured once
    package = infer_with_twinfer(cells, GENES, time_points=time_points, seed=101010 + replicate, correction="none").iloc[0]
    # the same split (same rng calls as sample_cells_once): the cross group
    t1, t2 = time_points
    rows_t1 = table[table["time_step"] == t1].set_index(["clone_id", "replicate"])
    rows_t2 = table[table["time_step"] == t2].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_t1.index.get_level_values(0)) & set(rows_t2.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + replicate)
    _, _, cross = split_clones(both, split, rng)
    sister_t1 = rng.randint(1, 3, len(cross))
    at_t1 = rows_t1.reindex(list(zip(cross, sister_t1)))[GENES].to_numpy(float)
    at_t2 = rows_t2.reindex(list(zip(cross, 3 - sister_t1)))[GENES].to_numpy(float)

    observed = {"rho_dag_xy": spearman(at_t1[:, 0], at_t2[:, 1]), "rho_dag_yx": spearman(at_t1[:, 1], at_t2[:, 0])}
    sigmas = {s: float(package[CROSS_COLUMNS[s][1]]) for s in CROSS_STATISTICS}
    worst = max(check(f"{scenario} observed {s}", observed[s], package[CROSS_COLUMNS[s][0]]) for s in CROSS_STATISTICS)

    rng = np.random.RandomState(settings["seed"])
    n, n_cross = settings["n_draws"], len(at_t1)
    draws = {s: np.empty(n) for s in CROSS_STATISTICS}
    for k in range(n):
        # cross-group re-pairing: the 20 h cells are permuted against the 1 h cells
        perm = rng.permutation(n_cross)
        draws["rho_dag_xy"][k] = spearman(at_t1[:, 0], at_t2[perm, 1])
        draws["rho_dag_yx"][k] = spearman(at_t1[:, 1], at_t2[perm, 0])
    print(f"{scenario} (causal_direction_inference, replicate {replicate}, {n_cross} cross clones): {n} shuffles, own functions = package to {worst:.1e}", flush=True)
    causal_direction = pd.read_csv(CAUSAL_DIRECTION_TABLE)
    rows = summary_rows(scenario, "causal_direction_inference", replicate, observed, sigmas, draws, n_cross)
    for r in rows:
        r["null_method"] = "cross_pair_permutation"
        r["median_observed_100_replicates"] = causal_direction.loc[causal_direction.scenario == scenario, CROSS_COLUMNS[r["statistic"]][0]].median()
        check(f"{scenario} causal_direction_inference table {r['statistic']}", r["observed"],
              causal_direction.loc[(causal_direction.scenario == scenario) & (causal_direction.replicate == replicate), CROSS_COLUMNS[r["statistic"]][0]].iloc[0])
    return long_draws(scenario, draws), rows


def run(job):
    """Run one job of kind ``twin`` or ``cross`` (worker of the process pool)."""
    kind, scenario, settings = job
    return (twin_job if kind == "twin" else cross_job)((scenario, settings))


if __name__ == "__main__":
    settings = json.loads((HERE / "null_settings.json").read_text())
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = ([("twin", s, settings) for s in settings["twin_statistics"]["scenarios"]]
            + [("cross", s, settings) for s in settings["twin_cross_correlation"]["scenarios"]])
    with mp.Pool(3) as pool:                                   # 3 processes: archive reading is the slow part (login node limit 4 cores)
        results = pool.map(run, jobs, chunksize=1)
    draws = pd.concat([r[0] for r in results], ignore_index=True)
    summary = pd.DataFrame([row for r in results for row in r[1]])
    draws.to_csv(os.path.join(OUT_DIR, "null_shuffle_draws.csv"), index=False)
    summary.to_csv(os.path.join(OUT_DIR, "null_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.drop(columns=["figure", "n_draws"]).round(4).to_string(index=False))
    print(f"wrote {OUT_DIR}/null_shuffle_draws.csv and null_summary.csv")
