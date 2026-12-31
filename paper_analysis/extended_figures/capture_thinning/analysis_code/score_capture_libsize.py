"""Cell-level capture factor with a real library-size normalisation (log1p CP10k over many genes) instead of the ideal division by the
known factor s_cell (score_capture_thinning.py, conditions *_norm).

Measurement model per cell (one row = one cell at one time point; sisters measured independently):
  network genes     exactly as score_capture_thinning.measure (raw): stochastic_round(simulated x s_cell), then Binomial(., p) if p < 1.
                    The same seeds as the raw condition (cell_cv0.3 or both_p<p>_cv0.3) are used, so the network counts are identical to
                    that raw condition and only the normalisation differs.
  background genes  the rest of the transcriptome: G independent genes with Poisson counts Poisson(mu_g x s_cell x p). Their sum is
                    Poisson(M x s_cell x p) with M = sum mu_g, so only M (expected background UMIs per cell at s = 1, p = 1) matters and the
                    total is drawn directly (drawn after the network counts from the same generator).
  library size      L = sum of the observed network counts + the background total.
  normalisation     log1p(x / L x 1e4) (the CP10k recipe of the real data); a cell with L = 0 gives 0.
                    M = 0 ("libnet") = library size from the 2-3 network genes only.
Conditions: none (check), cell_cv0.3_lib<M>, both_p0.5_cv0.3_lib<M> for M in 0 (libnet), 200, 1000, 5000.
Scoring  : run_heterogeneity / run_causal_direction / run_motifs of score_capture_thinning.py (final analysis code of each figure, unchanged); "none" must reproduce the stored
           tables (same check). The "none" table is not written again (already in the folder, identical).
Outputs  : <out-dir>/<analysis>_<condition>.csv, libsize_mrna_means.csv. Default out-dir is the capture
           thinning folder, so plot_capture_thinning.py picks the new conditions up (series cell_lib).
Usage    : python3 score_capture_libsize.py [--jobs 32] [--out-dir DIR] [--analyses heterogeneity causal_direction motifs]
Requires : numpy, pandas, the twinfer package (the twinfer-code environment).
"""
import argparse
import os

import numpy as np
import pandas as pd

import score_capture_thinning as sct

CV = 0.3
LIB_M = (0, 200, 1000, 5000)
# seed index of the raw condition in score_capture_thinning.conditions(0.3): cell_cv0.3 = 4, both_p0.5_cv0.3 = 10
RAW_SEED_INDEX = {1.0: 4, 0.5: 10}


def conditions():
    """[(name, p, cv, spec)]; spec None = plain (condition none), else dict(M, seed_index)."""
    out = [("none", 1.0, 0.0, None)]
    for p, prefix in ((1.0, f"cell_cv{CV:g}"), (0.5, f"both_p0.5_cv{CV:g}")):
        for M in LIB_M:
            out.append((f"{prefix}_lib{'net' if M == 0 else M}", p, CV, dict(M=M, seed_index=RAW_SEED_INDEX[p])))
    return out


def measure_lib(counts, p, cv, M, rng):
    """Network counts as score_capture_thinning.measure (raw, same generator calls), then background total and log1p CP10k."""
    counts = np.asarray(counts, dtype=np.int64)
    sigma = np.sqrt(np.log(1 + cv ** 2))
    s = rng.lognormal(-sigma ** 2 / 2, sigma, size=counts.shape[0])
    scaled = counts * s[:, None]
    base = np.floor(scaled)
    x = (base + (rng.random(scaled.shape) < (scaled - base))).astype(np.int64)
    if p < 1:
        x = rng.binomial(x, p)
    background = rng.poisson(M * s * p) if M > 0 else np.zeros(counts.shape[0], dtype=np.int64)
    lib = x.sum(axis=1) + background
    with np.errstate(divide="ignore", invalid="ignore"):
        cp10k = np.where(lib[:, None] > 0, x / lib[:, None] * 1e4, 0.0)
    return np.log1p(cp10k)


_plain_measure = sct.measure


def measure(counts, p, cv, spec, rng):
    """Replaces sct.measure: spec None -> the original (condition none); else the library-size model."""
    if spec is None:
        return _plain_measure(counts, p, cv, False, rng)
    return measure_lib(counts, p, cv, spec["M"], rng)


def measure_table(table, genes, p, cv, spec, seed):
    """Return a copy of ``table`` whose ``genes`` columns are replaced by the measured (captured) counts; the seed is that of the raw condition when ``spec`` is given, so the underlying network counts are identical."""
    if spec is not None:
        seed = [seed[0], spec["seed_index"]] + list(seed[2:])            # the raw condition's seed: identical network counts
    out = table.copy()
    values = measure(out[genes].to_numpy(), p, cv, spec, np.random.default_rng(seed))
    for i, g in enumerate(genes):
        out[g] = values[:, i]
    return out


def measure_sister_arrays(arrays, genes, p, cv, spec, seed):
    """As ``measure_table`` for sister arrays ({gene: array}): the arrays are flattened, measured and reshaped."""
    if spec is not None:
        seed = [seed[0], spec["seed_index"]] + list(seed[2:])
    stacked = np.stack([arrays[g].reshape(-1) for g in genes], axis=1)
    values = measure(stacked, p, cv, spec, np.random.default_rng(seed))
    return {g: values[:, i].reshape(arrays[g].shape) for i, g in enumerate(genes)}


sct.measure = measure                                                    # run_heterogeneity / run_causal_direction / run_motifs look these up at call time
sct.measure_table = measure_table
sct.measure_sister_arrays = measure_sister_arrays


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyses", nargs="+", default=["heterogeneity", "causal_direction", "motifs"], choices=["heterogeneity", "causal_direction", "motifs"])
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--out-dir", default=os.path.join(sct.PROJECT, "final_figure_data", "capture_thinning", "analysis_data"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    conds = conditions()
    info = {c[0]: dict(capture=c[1], cv=c[2], normalised="none" if c[3] is None else "log1p_cp10k",
                       background_umis=np.nan if c[3] is None else c[3]["M"]) for c in conds}
    all_means = []
    for analysis, run in (("heterogeneity", sct.run_heterogeneity), ("causal_direction", sct.run_causal_direction), ("motifs", sct.run_motifs)):
        if analysis not in a.analyses:
            continue
        tables, mrna = run(conds, a.jobs)
        sct.check_against_stored(analysis, tables["none"])
        all_means += mrna
        for cname, t in tables.items():
            if cname != "none":
                t.assign(condition=cname, **info[cname]).to_csv(os.path.join(a.out_dir, f"{analysis}_{cname}.csv"), index=False)
        pd.DataFrame(all_means).to_csv(os.path.join(a.out_dir, "libsize_mrna_means.csv"), index=False)
    print(f"done: {a.out_dir}", flush=True)
