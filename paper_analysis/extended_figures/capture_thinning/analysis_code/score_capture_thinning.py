"""Capture thinning and cell-level capture variation of the Figure 2 simulations: score the stored 12,000-clone systems after
changing the mRNA counts the way sequencing would, and see how the z-scores shift.

Measurement models (every measured cell = one row = one cell at one time point; the two sisters are measured independently):
  uniform thinning     observed = Binomial(simulated, p): every molecule is detected with probability p (same p for all cells).
  cell-level factor    observed = stochastic_round(simulated x s_cell), s_cell log-normal with mean 1 and CV `cv` (default 0.3), the same for
                       all genes of the cell (library-size variation); stochastic rounding = floor + Bernoulli(fraction), so the expected
                       count is exactly simulated x s_cell.
  both                 the cell-level factor first, then uniform thinning of the result.
  normalised           (with a cell-level factor) the observed counts divided by s_cell before scoring: the best a library-size
                       normalisation could do. With 2-3 genes per system CP10k cannot be computed meaningfully, so the known factor is used.
Conditions (name: p, cv, normalised): none (1, 0, -), uniform_p0.9 / _p0.8 / _p0.5, cell_cv0.3 (1, 0.3, raw) and cell_cv0.3_norm,
  both_p0.9_cv0.3 (+ _norm), both_p0.8_cv0.3 (+ _norm), both_p0.5_cv0.3 (+ _norm). Protein columns are not changed (not used by the scores).
Seeds    : numpy default_rng([figure, condition index, configuration index, system]): every number is reproducible.
Scoring  : the final analysis code of each figure, imported unchanged (this script only supplies the changed systems):
             heterogeneity_vs_regulation  heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py: analyse_replicate, the four
                       plotted scenarios, systems 0-99, all N (time point 20 h)
             causal_direction_inference  causal_direction_inference/analysis_code/merged_replicates_12k.py: one, six scenarios, systems 0-99 (t1 1 h, t2 20 h)
             identifying_motifs  identifying_motifs/analysis_code/twin_cross_correlation_z_scores_motifs_12k.py: analyse / system_jobs, three motifs,
                       100 systems (merged pairs from merged_12k, feed-forward / mutual systems 50-99 from motifs_12k_clones)
           Same settings as the final tables (variance "exact", twin-clone cells only, clone split 1 : 1 : 2, seed 101010 + system).
Inputs   : final_figure_data/<figure>/simulation_data/merged_12k/*.tar.gz (+ identifying_motifs/simulation_data/motifs_12k_clones).
Outputs  : <out-dir>/fig<F>_<condition>.csv (the columns of the final table + condition, capture, cv, normalised); fig3_directed_<condition>.csv;
           <out-dir>/mrna_means.csv: mean observed mRNA per cell (per figure, configuration, gene, condition; the scored time points).
Check    : condition "none" must reproduce the shipped final tables exactly; the script stops if it does not.
Usage    : python score_capture_thinning.py [--jobs 32] [--out-dir DIR] [--figures 2 3 4] [--cv 0.3]
Requires : numpy, pandas, the twinfer package (the twinfer-code environment).
"""
import argparse
import io
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

PROJECT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
PA = os.path.join(PROJECT, "code", "TwINFER", "paper_analysis")
FFD = os.path.join(PROJECT, "final_figure_data")
for sub in ("heterogeneity_vs_regulation/analysis_code", "causal_direction_inference/analysis_code", "identifying_motifs/analysis_code"):
    sys.path.insert(0, os.path.join(PA, sub))
import twin_covariance_decomposition_z_scores as fig2                  # noqa: E402  heterogeneity_vs_regulation (final code)
import merged_replicates_12k as fig3                                   # noqa: E402  causal_direction_inference (final code)
import twin_cross_correlation_z_scores_motifs_12k as fig4              # noqa: E402  identifying_motifs (final code)

SHIPPED = {2: os.path.join(FFD, "heterogeneity_vs_regulation/analysis_data/twin_covariance_decomposition_z_scores.csv"),
           3: os.path.join(FFD, "causal_direction_inference/analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv"),
           4: os.path.join(FFD, "identifying_motifs/analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv")}
KEYS = {2: ["scenario", "rep", "N"], 3: ["scenario", "rep", "gene_x", "gene_y"], 4: ["motif", "rep", "gene_x", "gene_y"]}


def conditions(cv):
    """[(name, p, cv, normalised)] in a fixed order (the index is part of the seeds)."""
    out = [("none", 1.0, 0.0, False)] + [(f"uniform_p{p:g}", p, 0.0, False) for p in (0.9, 0.8, 0.5)]
    out += [(f"cell_cv{cv:g}", 1.0, cv, False), (f"cell_cv{cv:g}_norm", 1.0, cv, True)]
    for p in (0.9, 0.8, 0.5):
        out += [(f"both_p{p:g}_cv{cv:g}", p, cv, False), (f"both_p{p:g}_cv{cv:g}_norm", p, cv, True)]
    return out


def measure(counts, p, cv, normalised, rng):
    """counts: (cells, genes) simulated mRNA. Returns the observed values (see the header)."""
    counts = np.asarray(counts, dtype=np.int64)
    if cv == 0 and p >= 1:
        return counts.copy()
    s = None
    x = counts
    if cv > 0:
        sigma = np.sqrt(np.log(1 + cv ** 2))
        s = rng.lognormal(-sigma ** 2 / 2, sigma, size=counts.shape[0])      # mean 1, CV cv; one factor per cell
        scaled = counts * s[:, None]
        base = np.floor(scaled)
        x = (base + (rng.random(scaled.shape) < (scaled - base))).astype(np.int64)
    if p < 1:
        x = rng.binomial(x, p)
    if normalised:
        return x / s[:, None]
    return x


def measure_table(table, genes, p, cv, normalised, seed):
    """Return a copy of ``table`` whose ``genes`` columns are replaced by the measured counts (capture probability ``p``, cell-to-cell variation ``cv``, optional normalisation)."""
    out = table.copy()
    values = measure(out[genes].to_numpy(), p, cv, normalised, np.random.default_rng(seed))
    for i, g in enumerate(genes):
        out[g] = values[:, i]
    return out


def measure_sister_arrays(arrays, genes, p, cv, normalised, seed):
    """heterogeneity_vs_regulation arrays {gene: (clones, 2)}: every (clone, sister) entry is one cell."""
    stacked = np.stack([arrays[g].reshape(-1) for g in genes], axis=1)        # (cells, genes)
    values = measure(stacked, p, cv, normalised, np.random.default_rng(seed))
    return {g: values[:, i].reshape(arrays[g].shape) for i, g in enumerate(genes)}


def means(figure, condition, name, genes, data):
    """Rows with the mean mRNA count per cell of every gene (averaged over the systems), for one condition and configuration."""
    rows = []
    for g in genes:
        vals = [np.asarray(d[g], dtype=float).mean() for d in data.values()]
        rows.append(dict(figure=figure, condition=condition, configuration=name, gene=g, mean_mRNA_per_cell=float(np.mean(vals))))
    return rows


# ---------------------------------------------------------------- heterogeneity_vs_regulation
def run_fig2(conds, jobs):
    """heterogeneity_vs_regulation under every capture condition: load the merged archives, measure the sister arrays, score them and return the z-score tables and the mRNA means."""
    reps = list(range(100))
    archives = sorted({fig2.archive_name(kind, c) for _, kind, source in fig2.SCENARIOS for c in source})
    sim = os.path.join(FFD, "heterogeneity_vs_regulation", "simulation_data", fig2.MERGED_FOLDER)
    with mp.Pool(min(jobs, len(archives))) as pool:
        raw = dict(pool.map(fig2.load_merged_archive, [(os.path.join(sim, f"{a}.tar.gz"), set(reps)) for a in archives]))
    fig2.SOURCE = "merged"
    tables, mrna = {}, []
    for ci, (cname, p, cv, norm) in enumerate(conds):
        changed = {a: {k: measure_sister_arrays(arr, fig2.GENES, p, cv, norm, [2, ci, ai, k]) for k, arr in raw[a].items()}
                   for ai, a in enumerate(archives)}
        for a in archives:
            mrna += means(2, cname, a, fig2.GENES, changed[a])
        fig2.SYSTEMS.clear()
        fig2.SYSTEMS.update(changed)                                    # read by merged_sisters in the workers (fork)
        with mp.Pool(jobs) as pool:
            res = pool.map(fig2.analyse_replicate, [(os.path.dirname(sim), r, fig2.DEFAULT_N_TWINS) for r in reps], chunksize=1)
        tables[cname] = pd.DataFrame([row for rows in res for row in rows])
        print(f"heterogeneity_vs_regulation, {cname}: {len(tables[cname])} rows", flush=True)
    return tables, {}, mrna


# ---------------------------------------------------------------- causal_direction_inference
def run_fig3(conds, jobs):
    """causal_direction_inference under every capture condition: load the merged systems, measure the tables, score them (also the direction) and return the z-score tables and the mRNA means."""
    systems = list(range(100))
    time_points, split = [1, 20], [1, 1, 2]
    sim = os.path.join(FFD, "causal_direction_inference", "simulation_data")
    names = list(fig3.SCENARIOS)
    with mp.Pool(min(jobs, len(names))) as pool:
        raw = dict(pool.map(fig3.load_merged_systems, [(sim, s, set(systems), time_points) for s in names]))
    fig3.SOURCE = "merged"
    tables, directed, mrna = {}, {}, []
    for ci, (cname, p, cv, norm) in enumerate(conds):
        changed = {s: {k: measure_table(t, fig3.GENES, p, cv, norm, [3, ci, si, k]) for k, t in raw[s].items()} for si, s in enumerate(names)}
        for s in names:
            mrna += means(3, cname, s, fig3.GENES, changed[s])
        fig3.SYSTEMS.clear()
        fig3.SYSTEMS.update(changed)                                    # read by merged_table in the workers (fork)
        job_list = [(sim, s, k, time_points, split, 0, 2) for k in systems for s in names]   # the order of merged_replicates_12k.py
        with mp.Pool(jobs) as pool:
            res = pool.map(fig3.one, job_list, chunksize=1)
        tables[cname] = pd.concat([r[0] for r in res], ignore_index=True)
        directed[cname] = pd.DataFrame([r[1] for r in res])
        print(f"causal_direction_inference, {cname}: {len(tables[cname])} rows", flush=True)
    return tables, directed, mrna


# ---------------------------------------------------------------- identifying_motifs
def run_fig4(conds, jobs):
    """identifying_motifs (motifs) under every capture condition: load the merged and the 12k systems, measure the tables, score them and return the z-score tables and the mRNA means."""
    time_points, split = [1, 20], [1, 1, 2]
    motifs = list(fig4.MOTIFS)
    job_list = [j for m in motifs for j in fig4.system_jobs(PROJECT, m, 100, time_points, split)]
    merged = {m: {j[3] for j in job_list if j[0] == "merged_6k" and j[2] == m} for m in motifs}
    with mp.Pool(min(jobs, len(motifs))) as pool:
        raw = dict(pool.map(fig4.load_merged_systems, [(PROJECT, m, merged[m], tuple(time_points), merged[m]) for m in motifs]))
    for j in job_list:                                                  # feed-forward / mutual systems 50-99: the 12,000-clone files
        if j[0] == "simulated_12k":
            _, project, m, rep_index, sim_rep = j[:5]
            t = pd.read_csv(fig4.find_file_12k(project, m, sim_rep), usecols=fig4.COLUMNS)
            raw[m][rep_index] = t[t["time_step"].isin(time_points)]
    fig4.SOURCE = "merged"
    tables, mrna = {}, []
    for ci, (cname, p, cv, norm) in enumerate(conds):
        changed = {m: {k: measure_table(t, fig4.GENES, p, cv, norm, [4, ci, mi, k]) for k, t in raw[m].items()} for mi, m in enumerate(motifs)}
        for m in motifs:
            mrna += means(4, cname, m, fig4.GENES, changed[m])
        fig4.SYSTEMS.clear()
        fig4.SYSTEMS.update(changed)                                    # merged and real-12k systems, keyed by system index
        with mp.Pool(jobs) as pool:
            res = pool.map(fig4.analyse, job_list, chunksize=1)
        tables[cname] = pd.concat(res, ignore_index=True)
        print(f"identifying_motifs, {cname}: {len(tables[cname])} rows", flush=True)
    return tables, {}, mrna


def check_against_shipped(figure, table):
    """Condition "none" must give the shipped final table exactly."""
    shipped = pd.read_csv(SHIPPED[figure])
    if figure == 2:
        shipped = shipped[~shipped.scenario.str.contains("drift")]
    # compare as written: the shipped table was read back from csv, which rounds the last bits of the in-memory floats (up to ~1e-13)
    table = pd.read_csv(io.StringIO(table.to_csv(index=False)))
    a = table.sort_values(KEYS[figure]).reset_index(drop=True)
    b = shipped.sort_values(KEYS[figure]).reset_index(drop=True)
    same = set(a.columns) == set(b.columns) and len(a) == len(b) and a.equals(b[a.columns])
    print(f"figure {figure}, condition none reproduces the shipped table: {same}", flush=True)
    if not same:
        raise SystemExit(f"figure {figure}: condition none does not reproduce {SHIPPED[figure]}; the other conditions are not written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", type=int, nargs="+", default=[2, 3, 4], choices=[2, 3, 4])
    ap.add_argument("--cv", type=float, default=0.3, help="CV of the cell-level capture factor")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--out-dir", default=os.path.join(PROJECT, "analysis_data", "capture_thinning_20261129"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    conds = conditions(a.cv)
    info = {c[0]: dict(capture=c[1], cv=c[2], normalised=c[3]) for c in conds}
    all_means = []
    for figure, run in ((2, run_fig2), (3, run_fig3), (4, run_fig4)):
        if figure not in a.figures:
            continue
        tables, directed, mrna = run(conds, a.jobs)
        check_against_shipped(figure, tables["none"])
        all_means += mrna
        for cname, t in tables.items():
            t.assign(condition=cname, **info[cname]).to_csv(os.path.join(a.out_dir, f"fig{figure}_{cname}.csv"), index=False)
        for cname, t in directed.items():
            t.assign(condition=cname, **info[cname]).to_csv(os.path.join(a.out_dir, f"fig{figure}_directed_{cname}.csv"), index=False)
        pd.DataFrame(all_means).to_csv(os.path.join(a.out_dir, "mrna_means.csv"), index=False)
    print(f"done: {a.out_dir}", flush=True)
