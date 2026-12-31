"""Capture thinning and cell-level capture variation of the Figure 2 simulations: score the stored 12,000-clone replicates after
changing the mRNA counts the way sequencing would, and see how the z-scores shift.

Measurement models (every measured cell = one row = one cell at one time point; the two sisters are measured independently):
  uniform thinning     observed = Binomial(simulated, p): every molecule is detected with probability p (same p for all cells).
  cell-level factor    observed = stochastic_round(simulated x s_cell), s_cell log-normal with mean 1 and CV `cv` (default 0.3), the same for
                       all genes of the cell (library-size variation); stochastic rounding = floor + Bernoulli(fraction), so the expected
                       count is exactly simulated x s_cell.
  both                 the cell-level factor first, then uniform thinning of the result.
  normalised           (with a cell-level factor) the observed counts divided by s_cell before scoring: the best a library-size
                       normalisation could do. With 2-3 genes per replicate CP10k cannot be computed meaningfully, so the known factor is used.
Conditions (name: p, cv, normalised): none (1, 0, -), uniform_p0.9 / _p0.8 / _p0.5, cell_cv0.3 (1, 0.3, raw) and cell_cv0.3_norm,
  both_p0.9_cv0.3 (+ _norm), both_p0.8_cv0.3 (+ _norm), both_p0.5_cv0.3 (+ _norm). Protein columns are not changed (not used by the scores).
Seeds    : numpy default_rng([SEED_NUMBER of the analysis, condition index, configuration index, replicate]): every number is reproducible.
Scoring  : the final analysis code of each figure, imported unchanged (this script only supplies the changed replicates):
             heterogeneity_vs_regulation  heterogeneity_vs_regulation/analysis_code/twin_coexpression_decomposition_z_scores.py: analyse_replicate, the four
                       plotted scenarios, replicates 0-99, all N (time point 20 h)
             causal_direction_inference  causal_direction_inference/analysis_code/score_causal_scenarios.py: one, six scenarios, replicates 0-99 (t1 1 h, t2 20 h)
             identifying_motifs  identifying_motifs/analysis_code/score_motifs.py: analyse, three motifs,
                       replicates 0-99
           Same settings as the final tables (variance "exact", twin-clone cells only, clone split 1 : 1 : 2, seed 101010 + replicate).
Inputs   : final_figure_data/<analysis folder>/simulation_data/*.tar.gz.
Outputs  : <out-dir>/<analysis>_<condition>.csv (the columns of the final table + condition, capture, cv, normalised);
           <out-dir>/mrna_means.csv: mean observed mRNA per cell (per analysis, configuration, gene, condition; the scored time points).
Check    : condition "none" must reproduce the stored final tables exactly; the script stops if it does not.
Usage    : python3 score_capture_thinning.py [--jobs 32] [--out-dir DIR] [--analyses heterogeneity causal_direction motifs] [--cv 0.3]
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
REPO = os.environ.get("TWINFER_CODE_ROOT") or os.path.join(PROJECT, "code", "TwINFER")        # the repository (set by env.sh)
PA = os.path.join(REPO, "paper_analysis")
FFD = os.path.join(PROJECT, "final_figure_data")
for sub in ("heterogeneity_vs_regulation/analysis_code", "causal_direction_inference/analysis_code", "identifying_motifs/analysis_code"):
    sys.path.insert(0, os.path.join(PA, sub))
import twin_coexpression_decomposition_z_scores as heterogeneity     # heterogeneity_vs_regulation
import score_causal_scenarios as causal_direction     # causal_direction_inference
import score_motifs as motif_scores     # identifying_motifs

STORED = {"heterogeneity": os.path.join(FFD, "heterogeneity_vs_regulation/analysis_data/twin_coexpression_decomposition_z_scores.csv"),
           "causal_direction": os.path.join(FFD, "causal_direction_inference/analysis_data/twin_cross_correlation_z_scores.csv"),
           "motifs": os.path.join(FFD, "identifying_motifs/analysis_data/twin_cross_correlation_z_scores_motifs.csv")}
SEED_NUMBER = {"heterogeneity": 2, "causal_direction": 3, "motifs": 4}                    # first number of the random seed of each analysis
KEYS = {"heterogeneity": ["scenario", "replicate", "N"], "causal_direction": ["scenario", "replicate", "gene_x", "gene_y"], "motifs": ["motif", "replicate", "gene_x", "gene_y"]}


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


def means(analysis, condition, name, genes, data):
    """Rows with the mean mRNA count per cell of every gene (averaged over the replicates), for one condition and configuration."""
    rows = []
    for g in genes:
        vals = [np.asarray(d[g], dtype=float).mean() for d in data.values()]
        rows.append(dict(analysis=analysis, condition=condition, configuration=name, gene=g, mean_mRNA_per_cell=float(np.mean(vals))))
    return rows


# ---------------------------------------------------------------- heterogeneity_vs_regulation
def run_heterogeneity(conds, jobs):
    """heterogeneity_vs_regulation under every capture condition: load the archives, measure the sister arrays, score them and return the z-score tables and the mRNA means."""
    replicates = list(range(100))
    archives = sorted({c for _, _, source in heterogeneity.SCENARIOS for c in source})
    sim = os.path.join(FFD, "heterogeneity_vs_regulation", "simulation_data")
    with mp.Pool(min(jobs, len(archives))) as pool:
        raw = dict(pool.map(heterogeneity.load_archive, [(os.path.join(sim, f"{a}.tar.gz"), set(replicates)) for a in archives]))
    tables, mrna = {}, []
    for ci, (cname, p, cv, norm) in enumerate(conds):
        changed = {a: {k: measure_sister_arrays(arr, heterogeneity.GENES, p, cv, norm, [SEED_NUMBER["heterogeneity"], ci, ai, k]) for k, arr in raw[a].items()}
                   for ai, a in enumerate(archives)}
        for a in archives:
            mrna += means("heterogeneity", cname, a, heterogeneity.GENES, changed[a])
        heterogeneity.REPLICATES.clear()
        heterogeneity.REPLICATES.update(changed)                                    # read by scenario_data in the workers (fork)
        with mp.Pool(jobs) as pool:
            res = pool.map(heterogeneity.analyse_replicate, [(k, heterogeneity.DEFAULT_N_TWINS) for k in replicates], chunksize=1)
        tables[cname] = pd.DataFrame([row for rows in res for row in rows])
        print(f"heterogeneity_vs_regulation, {cname}: {len(tables[cname])} rows", flush=True)
    return tables, mrna


# ---------------------------------------------------------------- causal_direction_inference
def run_causal_direction(conds, jobs):
    """causal_direction_inference under every capture condition: load the replicates, measure the tables, score them and return the z-score tables and the mRNA means."""
    replicates = list(range(100))
    time_points, split = [1, 20], [1, 1, 2]
    sim = os.path.join(FFD, "causal_direction_inference", "simulation_data")
    names = list(causal_direction.SCENARIOS)
    with mp.Pool(min(jobs, len(names))) as pool:
        raw = dict(pool.map(causal_direction.load_replicates, [(sim, s, set(replicates), time_points) for s in names]))
    tables, mrna = {}, []
    for ci, (cname, p, cv, norm) in enumerate(conds):
        changed = {s: {k: measure_table(t, causal_direction.GENES, p, cv, norm, [SEED_NUMBER["causal_direction"], ci, si, k]) for k, t in raw[s].items()} for si, s in enumerate(names)}
        for s in names:
            mrna += means("causal_direction", cname, s, causal_direction.GENES, changed[s])
        causal_direction.REPLICATES.clear()
        causal_direction.REPLICATES.update(changed)                                    # read by replicate_table in the workers (fork)
        job_list = [(sim, s, k, time_points, split) for k in replicates for s in names]   # the order of score_causal_scenarios.py
        with mp.Pool(jobs) as pool:
            res = pool.map(causal_direction.one, job_list, chunksize=1)
        tables[cname] = pd.concat(res, ignore_index=True)
        print(f"causal_direction_inference, {cname}: {len(tables[cname])} rows", flush=True)
    return tables, mrna


# ---------------------------------------------------------------- identifying_motifs
def run_motifs(conds, jobs):
    """identifying_motifs (motifs) under every capture condition: load the replicates, measure the tables, score them and return the z-score tables and the mRNA means."""
    time_points, split = [1, 20], [1, 1, 2]
    motifs = list(motif_scores.MOTIFS)
    replicates = set(range(100))
    sim = os.path.join(FFD, "identifying_motifs", "simulation_data")
    job_list = [(m, k, time_points, split) for m in motifs for k in sorted(replicates)]
    with mp.Pool(min(jobs, len(motifs))) as pool:
        raw = dict(pool.map(motif_scores.load_replicates, [(sim, m, replicates, tuple(time_points)) for m in motifs]))
    tables, mrna = {}, []
    for ci, (cname, p, cv, norm) in enumerate(conds):
        changed = {m: {k: measure_table(t, motif_scores.GENES, p, cv, norm, [SEED_NUMBER["motifs"], ci, mi, k]) for k, t in raw[m].items()} for mi, m in enumerate(motifs)}
        for m in motifs:
            mrna += means("motifs", cname, m, motif_scores.GENES, changed[m])
        motif_scores.REPLICATES.clear()
        motif_scores.REPLICATES.update(changed)                                    # keyed by replicate
        with mp.Pool(jobs) as pool:
            res = pool.map(motif_scores.analyse, job_list, chunksize=1)
        tables[cname] = pd.concat(res, ignore_index=True)
        print(f"identifying_motifs, {cname}: {len(tables[cname])} rows", flush=True)
    return tables, mrna


def check_against_stored(analysis, table):
    """Condition "none" must give the stored final table exactly."""
    stored = pd.read_csv(STORED[analysis])
    if analysis == "heterogeneity":
        stored = stored[~stored.scenario.str.contains("drift")]
    # compare as written: the stored table was read back from csv, which rounds the last bits of the in-memory floats (up to ~1e-13)
    table = pd.read_csv(io.StringIO(table.to_csv(index=False)))
    a = table.sort_values(KEYS[analysis]).reset_index(drop=True)
    b = stored.sort_values(KEYS[analysis]).reset_index(drop=True)
    same = set(a.columns) == set(b.columns) and len(a) == len(b) and a.equals(b[a.columns])
    print(f"{analysis}, condition none reproduces the stored table: {same}", flush=True)
    if not same:
        raise SystemExit(f"{analysis}: condition none does not reproduce {STORED[analysis]}; the other conditions are not written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyses", nargs="+", default=["heterogeneity", "causal_direction", "motifs"], choices=["heterogeneity", "causal_direction", "motifs"])
    ap.add_argument("--cv", type=float, default=0.3, help="CV of the cell-level capture factor")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--out-dir", default=os.path.join(PROJECT, "final_figure_data", "capture_thinning", "analysis_data"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    conds = conditions(a.cv)
    info = {c[0]: dict(capture=c[1], cv=c[2], normalised=c[3]) for c in conds}
    all_means = []
    for analysis, run in (("heterogeneity", run_heterogeneity), ("causal_direction", run_causal_direction), ("motifs", run_motifs)):
        if analysis not in a.analyses:
            continue
        tables, mrna = run(conds, a.jobs)
        check_against_stored(analysis, tables["none"])
        all_means += mrna
        for cname, t in tables.items():
            t.assign(condition=cname, **info[cname]).to_csv(os.path.join(a.out_dir, f"{analysis}_{cname}.csv"), index=False)
        pd.DataFrame(all_means).to_csv(os.path.join(a.out_dir, "mrna_means.csv"), index=False)
    print(f"done: {a.out_dir}", flush=True)
