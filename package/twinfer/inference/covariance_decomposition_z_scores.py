"""Covariance decomposition z-scores of twin pairs: z_rho, z_rho_s and z_rho_Delta.

Used by every figure that scores a pair of genes with twin data (heterogeneity_vs_regulation, parameter_scan, ...).

Input    : for two genes X and Y, the expression in the two sisters of N twin pairs, as two arrays of shape (N, 2)
           (column 0 = sister 1, column 1 = sister 2). `sister_arrays` builds them from a table with the columns
           clone_id, replicate (1, 2), time_step and one column per gene.
Output   : `twin_stats(x, y)` returns a dictionary with
             z_rho        z-score of the expression correlation rho
             z_rho_s      z-score of the twin-shared correlation rho_s
             z_rho_Delta  z-score of the twin-difference correlation (rho-hat_Delta)
           and the quantities they are built from.

Definitions (ranks are taken over all 2N cells of a gene, ties get the average rank, ranks are centred)
  S            Spearman correlation of X and Y over all cells (both sisters)
  rho_s        cross-sister (twin-shared) part: correlation of X in sister 1 with Y in sister 2, and of X in sister 2 with Y in sister 1
  U            S - rho_s, the part not shared between sisters
  h_x, h_y     sister correlation of each gene (how similar the two sisters are); negative values are set to 0 in the null variances
  sigma_rho    null standard deviation of S,  sqrt((0.5 + 0.5 h_x h_y) / N)
  z_rho        S / sigma_rho
  z_rho_s      sign(S) * rho_s / sqrt((1 + S^2 + h_x h_y) / (2N))
  r_delta      correlation of the sister differences of X and Y;   z_rho_Delta = r_delta * sqrt(N)
  A_s, A_u     rho_s / sigma_rho and U / sigma_rho (z_rho = A_s + A_u);   c = sqrt((1 - h_x)(1 - h_y)) / (sqrt(N) sigma_rho)  (A_u = c z_rho_Delta)
N is always the number of twin pairs. The formulas are analytic: no shuffling is needed.

`infer_with_twinfer(table, genes, time_points)` scores the gene pairs of a table. It sets up three scenarios (chosen automatically from the
table, or with `scenario=`):
  "single_time_point"    twin pairs (columns clone_id, replicate 1/2, time_step) at ONE time -> z_rho, z_rho_s, z_rho_Delta per gene pair
  "multiple_time_points" the same table with several time points: for every pair of time points (t_a < t_b) the clones are split at random
                         (fixed seed, `split`, default 1:1:2) into twin pairs at t_a, twin pairs at t_b and a cross group (one sister at
                         t_a, the other sister at t_b). At each of t_a and t_b the covariance z-scores use the twin pairs of that group
                         ([2026-11-22] default include_singletons=False; with True, as before, z_rho also uses the cross-group sister
                         measured then, as a singleton), with the clone-size statistics below. The cross group gives
                         the directed cross-time correlations rho_dag_xy = corr(X at t_a, Y at t_b) and rho_dag_yx (Spearman) and
                         z_dag = rho_dag * sqrt(N_cross - 1). A larger |z_dag_xy| than |z_dag_yx| points to X -> Y; the test is
                         delta = |rho_dag_xy| - |rho_dag_yx| with the permutation p-value p_delta.
  "clones"               real data: one row per cell with clone_id and the genes (no replicate column), clones of any size, singletons
                         allowed, one time point -> the TwinScore statistics below (all gene pairs, or regulators x targets).
(The cross-time direction for real data with several time points is not implemented.)
A gene without variance (at a time point, or in the cross group) gives NaN in every statistic of its pairs.
`save_to=<path>` saves the result table and the settings of the call (`save_result`).
Every pair also gets an inference scenario (column `inference_scenario`, see `classify_inference_scenario`):
  1  nothing                         z_rho not significant
  2  regulation                      z_rho significant, z_rho_s not significant
  3  regulation + heterogeneity      z_rho significant, z_rho_s significant and z_rho_Delta significant
  4  heterogeneity (shared state)    z_rho significant, z_rho_s significant, z_rho_Delta not significant
Significant means |z| above 1.96 (z_rho), 2.326 (z_rho_s) and 1.96 (z_rho_Delta). For many pairs at once (the "clones" scenario, real data) z_rho is
instead tested with Benjamini-Hochberg over all pairs scored (significant when q_rho <= 0.05), and z_rho_Delta with Benjamini-Hochberg over the
pairs whose z_rho is significant (q_rho_Delta <= 0.05), as Stages I and III of the TwinScore procedure (`correction`, `fdr`; z_rho_s keeps its threshold). The twin-pair scenarios score one pre-specified pair per simulated system and use no correction by default.

Cells used ([2026-11-22], `include_singletons=`): by default (False) only cells of clones with >= 2 cells are used, ranked among themselves,
so rho, S, rho_s and rho_Delta describe the same cells and rho (= S) = rho_s + rho_Delta sqrt((1 - h_x)(1 - h_y)) holds exactly (unfloored h).
With several time points the cross-group sisters then no longer enter the statistics at t_a / t_b. include_singletons=True keeps every cell
in the ranks and in rho (Stage I), as before 2026-11-22: more Stage I power when most cells are singletons (e.g. hPSC endo2: about half of the
direction-tested pairs), but rho then describes other cells than the twin terms.

Clones of any size (real data): `clone_twin_stats(x, y, clone)` and `clone_twin_stats_matrix(X, Y, clone)` take one value per cell and a
clone label per cell (singletons allowed) instead of (N, 2) arrays and follow the TwinScore procedure of twinscore_pdf_candidates.py
(with include_singletons=True; by default the singletons are dropped first, see "Cells used"):
  ranks         clone-weighted mid-ranks over ALL cells (cell weight 1/n_c, so a singleton has weight 1)
  twin terms    S, rho_s, U, h, rho_Delta from ALL within-clone cell pairs of clones with n_c >= 2, each clone's weight 1 split over its
                P_c = n_c (n_c - 1) / 2 pairs; ranks centred over the twin cells
  Stage I       rho = clone-weighted Spearman correlation over all cells (singletons included);
                sigma_rho = sqrt(sum_c [1/n_c + (1 - 1/n_c) h_x h_y]) / N_1                       (N_1 = number of clones, singletons too)
  shared        z_rho_s = sign(S) rho_s / sigma_rho_s,  sigma_rho_s^2 = sum_{n_c>=2} [1 + S^2 + (n_c-2)(h_x+h_y) + (n_c^2-3n_c+3) h_x h_y] / (2 P_c) / N_t^2
  unshared      z_rho_Delta = rho_Delta / sigma_D,  sigma_D^2 = sum_{n_c>=2} 1/(n_c - 1) / N_t^2                                (N_t = clones with n_c >= 2)
  h_x, h_y are floored at 0. For clones that all have two cells and no singletons these are exactly the formulas of `twin_stats`.
  The values are used as given: normalise (e.g. CP10k) before calling.

Variance (`variance=`, every function that returns z-scores; [2026-11-18]; [2026-12-03] "sandwich" removed, see below):
  "exact"     ([2026-11-22] default) z_rho and z_rho_s with the package SDs (formulas above); z_rho_Delta with the EXACT within-clone permutation
              SD (null: inside every clone the values of one gene are permuted among its cells; ranks do not change)
                  sigma_D^2 = sum_{n_c>=2} 4 SS_x,c SS_y,c / (n_c - 1)^3 / (dd_x dd_y),   twins: sum d_x^2 d_y^2 / (sum d_x^2 sum d_y^2)
              (SS_x,c = within-clone sum of squares of x's ranks in clone c, dd_x = sum_c 2 SS_x,c / (n_c - 1)); it equals the package SD only
              when every clone carries an average share of the spread. n_eff = (sum_c v_c)^2 / sum_c v_c^2, v_c = 4 SS_x,c SS_y,c / (n_c - 1)^3, is the
              effective number of contributing clones: p_rho_Delta is the normal p when n_eff >= N_EFF_MIN (20; calibrated against 10,000 exact
              shuffles per pair on FM01 and hPSC endo2, to p = 1e-3) and otherwise an exact shuffle p (exact_shuffle_p_rho_Delta; adaptive number
              of shuffles, 1e4 up to max_shuffles = 1e5 by default; B_rho_Delta = shuffles used, 0 for the normal p). Benjamini-Hochberg and the
              inference scenario use p_rho_Delta. Cross-time correlation: z_dag = rho_dag / sigma_dag with the exact re-pairing SD
              sqrt(V V' / (m - 1)), which for ranks standardised over the m cross clones is 1 / sqrt(m - 1) (= the package value); the direction
              test z_dir_xy = (|rho_dag_xy| - |rho_s_tb|) / sqrt(sigma_dag^2 + sigma_rho_s_tb^2 - 2 sign(rho_dag) sign(rho_s) Cov) (z_dir, with Cov
              the delete-one-clone jackknife covariance of the two estimates, jackknife_covariance_rho_dag_rho_s; Cov = 0 when no clone is in both
              the cross group and the twin pairs at t_b, which holds for the random split of this function).
              Why: the package SD of rho_Delta assumes every clone has average spread and that the sizes of x's and y's within-clone differences
              are independent; with a zero floor (mutual repression) or branches (drift) it is wrong in either direction (simulations: package SD
              1.48x the true SD in mutual repression, exact 0.99x), and with few contributing clones the bell curve fails (FM01 pairs with n_eff < 10:
              tails at |z| > 3.29 up to 4x nominal). The sandwich variance was not adopted (it collapses for rarely co-expressed genes) and was removed on 2026-12-03.
  "package"   (the default before 2026-11-22) the formulas above.
  [2026-12-03 removed (user: "remove sandwich from the score entirely - it is a terrible estimate"); the former text:]
  #   "sandwich"  the standard deviation of each correlation is estimated from the data (influence-function / sandwich variance), with
  #               the independent unit as the observation: for rho one clone (singletons included), for rho_s and rho_Delta one
  #               clone with n_c >= 2 (all its within-clone pairs together), for rho_dag one cross clone. For a correlation
  #               r = mean(x y) of standardised values, u_unit = (sum of x y over the unit) - r (sum of x^2 + y^2 over the unit) / 2 with the
  #               same weights as the estimate, and Var(r) = var(u) / (number of units). No distribution is assumed and the twin dependence
  #               stays inside a unit, so no h correction is needed. sigma_rho, sigma_rho_s, sigma_D then hold the sandwich SDs and
  #               z_rho = rho / sigma_rho, z_rho_s = sign(S) rho_s / sigma_rho_s, z_rho_Delta = rho_Delta / sigma_D, z_dag = rho_dag / sigma_dag.
  #               With several time points it also adds sigma_dag_xy, sigma_dag_yx and the direction test
  #               z_dir_xy = (|rho_dag_xy| - |rho_s_tb|) / sqrt(sigma_dag_xy^2 + sigma_rho_s_tb^2) (z_dir_yx likewise); a direction is supported when
  #               z_dir > 1.96 (the cross group and the twin pairs at t_b are different clones, so the variances add).
  #               The point estimates (rho, S, rho_s, rho_Delta, rho_dag) are identical in both modes; only the standard deviations differ.
  #               Low expression [2026-11-19]: when gene_x or gene_y is expressed (value > 0) in fewer than MIN_EXPRESSED_FRACTION (5%) of the
  #               cells of a statistic, that pair uses the PACKAGE standard deviations instead (sigma_rho, sigma_rho_s, sigma_D from the formulas
  #               above, sigma_dag = 1 / sqrt(N_cross - 1)), so all its z-scores and z_dir are package-based. The result also gets the column
  #               low_expression (gene below the threshold in the cells used; twin_stats adds the key) and a warning names the genes.
  #               Why: checked against the spread over independent simulated systems (figures 2-4) and a re-ranking clone bootstrap (parameter
  #               scan, 2026-11-19): the sandwich matches both for well-expressed genes (ranking over all cells adds nothing measurable), but with
  #               few expressed cells any data-based SD (sandwich or bootstrap) is unstable and often far too small: no-regulation false
  #               positives 18-20% at <= 1% expressed cells, 6-9% at 1-2%, while the package formulas stay at ~5%.
  #               # [2026-11-19 replaced: the flag only warned]
  #               # Expression check: with "sandwich", a gene expressed (value > 0) in fewer than MIN_EXPRESSED_FRACTION (5%) of the cells used is
  #               # flagged: the result gets the column low_expression (True when gene_x or gene_y is below the threshold; twin_stats adds the key
  #               # low_expression) and a warning names the genes and asks to switch them to variance="package".
  #               # Checked against the spread over independent simulated systems (figures 2-4 and the parameter scan): calibrated for
  #               # z_rho_Delta and z_dir; for z_rho, z_rho_s and z_dag it is too small when a gene is almost never expressed (mean mRNA below
  #               # about 0.02 per cell), which raises false positives there.

Requires : numpy, pandas, scipy.
Example  : from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
           result = infer_with_twinfer(table, ["gene_1_mRNA", "gene_2_mRNA"], time_points=[20])        # one time point
           result = infer_with_twinfer(table, ["gene_1_mRNA", "gene_2_mRNA"], time_points=[1, 20])     # two time points, with cross-correlation
           result = infer_with_twinfer(cells, panel, regulators=tfs, targets=genes)                    # real data: one row per cell, clone_id
"""
# [2026-10-24 renamed: z_rho_delta, q_rho_delta, rho_delta and q_values_of_z_rho_delta to z_rho_Delta, q_rho_Delta, rho_Delta, q_values_of_z_rho_Delta]
import json
import os
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

# STAT_COLUMNS = ["z_rho", "z_rho_s", "z_rho_Delta", "h_x", "h_y", "S", "C", "U", "sigma_rho", "A_s", "A_u", "c", "r_delta"]   # [2026-11-18 renamed: C -> rho_s]
STAT_COLUMNS = ["z_rho", "z_rho_s", "z_rho_Delta", "h_x", "h_y", "S", "rho_s", "U", "sigma_rho", "A_s", "A_u", "c", "r_delta"]
# VARIANCES = ("package", "sandwich")                                  # [2026-11-18] see "Variance" in the module header   # [2026-11-22 replaced: + "exact" (new default)]
# VARIANCES = ("exact", "package", "sandwich")                       # [2026-11-22] see "Variance" in the module header   # [2026-12-03 replaced: sandwich removed]
VARIANCES = ("exact", "package")                                     # [2026-12-03] see "Variance" in the module header (no "sandwich")
DEFAULT_VARIANCE = "exact"                                           # [2026-11-22] new default (user decision 2026-11-22)
# MIN_EXPRESSED_FRACTION = 0.05                                        # [2026-11-18] sandwich: genes expressed in fewer cells are flagged      [2026-12-03 removed with the sandwich variance]
N_EFF_MIN = 20                                                       # [2026-11-22] exact: z_rho_Delta uses the normal p when n_eff >= N_EFF_MIN, else the shuffle p
# SHUFFLE_START, SHUFFLE_MAX, SHUFFLE_CHUNK = 10_000, 1_000_000, 10_000  # [2026-11-22] adaptive number of within-clone shuffles   # [2026-11-22 replaced: cap 1e6 -> 1e5 (cost)]
SHUFFLE_START, SHUFFLE_MAX, SHUFFLE_CHUNK = 10_000, 100_000, 10_000  # [2026-11-22] adaptive number of within-clone shuffles (see exact_shuffle_p_rho_Delta);
                                                                     # default cap 1e5 (p floor ~1e-5; ~12 s per escalated pair in FM01), raise with max_shuffles
SHUFFLE_MIN_EVENTS = 10                                              # [2026-11-22] escalate while fewer null values are at least as extreme as observed


def expressed_fraction(values):
    """Fraction of cells with a value > 0 (one number per column of a cells x genes array, or one number for a 1-d array)."""
    return (np.asarray(values, float) > 0).mean(axis=0)


# def _warn_low_expression(genes, fractions):      [2026-12-03 removed with the sandwich variance (_warn_low_expression, _low_expressed)]
    # """[2026-11-18] Warning for genes expressed in fewer than MIN_EXPRESSED_FRACTION of the cells under the sandwich variance."""
    # import warnings
    # low = [f"{g} ({100 * f:.1f}%)" for g, f in zip(genes, fractions) if f < MIN_EXPRESSED_FRACTION]
    # if low:
        # warnings.warn(f"variance='sandwich': {len(low)} gene(s) expressed in fewer than {100 * MIN_EXPRESSED_FRACTION:.0f}% of the cells: "
                      # + ", ".join(low[:20]) + (" ..." if len(low) > 20 else "")
                      # # + ". The sandwich standard deviation is unreliable for such genes (too small: false positives); switch their pairs to "
                      # #   "variance='package'. Their pairs are marked in the column low_expression.", stacklevel=3)   # [2026-11-19 replaced: automatic package SD]
                      # + ". The sandwich standard deviation is unreliable for such genes (too small: false positives), so their pairs use the "
                        # "package standard deviations; they are marked in the column low_expression.", stacklevel=3)
    # return {g for g, f in zip(genes, fractions) if f < MIN_EXPRESSED_FRACTION}
# 
# 
# def _low_expressed(*values):
    # """[2026-11-19] True when any of the given value arrays has fewer than MIN_EXPRESSED_FRACTION of its cells > 0 (sandwich -> package SD)."""
    # return bool(min(float(expressed_fraction(np.ravel(np.asarray(v, float)))) for v in values) < MIN_EXPRESSED_FRACTION)


def _check_variance(variance):
    if variance not in VARIANCES:
        # raise ValueError(f"variance must be one of {VARIANCES}")      [2026-12-03 replaced: say that the sandwich variance was removed]
        raise ValueError(f"variance must be one of {VARIANCES}" + (" (the sandwich variance was removed on 2026-12-03)" if variance == "sandwich" else ""))


def average_rank(values):
    """Ranks 1..n of a 1-d array; ties get the average rank."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - counts + (counts + 1) / 2)[inverse]


# def twin_stats(x, y):   # [2026-11-18 replaced: variance option]
# def twin_stats(x, y, variance="package", warn=True):   # [2026-11-22 replaced: exact default]
def twin_stats(x, y, variance=DEFAULT_VARIANCE, warn=True):
    """Statistics of two genes in N twin pairs. x, y: arrays of shape (N, 2). Returns a dictionary with the keys of STAT_COLUMNS.
    variance: "exact" ([2026-11-22] default: package SDs for rho and rho_s, exact within-pair SD of rho_Delta
    sqrt(sum d_x^2 d_y^2 / (sum d_x^2 sum d_y^2)), adds sigma_D, n_eff, p_rho_Delta, B_rho_Delta), "package" (the formulas of the module
    header). [2026-12-03] "sandwich" removed.
    warn: no effect since 2026-12-03 (it warned on low expression under the sandwich variance); kept so that calls with warn= still work."""
    _check_variance(variance)
    n = len(x)
    rx = average_rank(x.ravel()).reshape(n, 2)
    ry = average_rank(y.ravel()).reshape(n, 2)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    mean_product = lambda a, b: ((a * b).sum(1) / 2).mean()          # mean over the two sisters, then over the twin pairs
    norm = np.sqrt(mean_product(rx, rx) * mean_product(ry, ry))
    S = ((rx[:, 0] * ry[:, 0] + rx[:, 1] * ry[:, 1]) / 2).mean() / norm
    C = ((rx[:, 0] * ry[:, 1] + rx[:, 1] * ry[:, 0]) / 2).mean() / norm
    h_x = (rx[:, 0] * rx[:, 1]).mean() / mean_product(rx, rx)
    h_y = (ry[:, 0] * ry[:, 1]).mean() / mean_product(ry, ry)
    hx_pos, hy_pos = max(0., h_x), max(0., h_y)
    sigma_rho = np.sqrt((0.5 + 0.5 * hx_pos * hy_pos) / n)
    sigma_delta = 1 / np.sqrt(n)
    dx, dy = rx[:, 0] - rx[:, 1], ry[:, 0] - ry[:, 1]
    r_delta = (dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum())
    sigma_C = np.sqrt((1 + S * S + hx_pos * hy_pos) / (2 * n))
    extra = {}
    if variance == "exact":                                          # [2026-11-22] same twin pairs as clones of two (same ranks and estimates)
        ex = clone_twin_stats(np.asarray(x, float).ravel(), np.asarray(y, float).ravel(), np.repeat(np.arange(n), 2), variance="exact",
                              include_singletons=True)
        sigma_delta = ex["sigma_D"]
        extra.update(sigma_D=sigma_delta, n_eff=ex["n_eff"], p_rho_Delta=ex["p_rho_Delta"], B_rho_Delta=ex["B_rho_Delta"],
                     sigma_rho_s=sigma_C)                            # package SD of rho_s (needed for z_dir); sigma_C is the package value here
    # if variance == "sandwich":                                       # [2026-11-18] same twin pairs as clones of two (same ranks and estimates)      [2026-12-03 removed: sandwich variance]
        # sd = clone_twin_stats(np.asarray(x, float).ravel(), np.asarray(y, float).ravel(), np.repeat(np.arange(n), 2), variance="sandwich")
        # # sigma_rho, sigma_C, sigma_delta = sd["sigma_rho"], sd["sigma_C"], sd["sigma_D"]   # [2026-11-18 renamed: C -> rho_s]
        # sigma_rho, sigma_C, sigma_delta = sd["sigma_rho"], sd["sigma_rho_s"], sd["sigma_D"]
        # fractions = [float(expressed_fraction(np.ravel(x))), float(expressed_fraction(np.ravel(y)))]
        # extra["low_expression"] = bool(min(fractions) < MIN_EXPRESSED_FRACTION)
        # # extra["sigma_C"], extra["sigma_D"] = sigma_C, sigma_delta      # [2026-11-18] needed for the direction test z_dir   # [2026-11-18 renamed: C -> rho_s]
        # extra["sigma_rho_s"], extra["sigma_D"] = sigma_C, sigma_delta      # [2026-11-18] needed for the direction test z_dir
        # if warn:
            # _warn_low_expression(["x", "y"], fractions)
    return dict(**extra,
        z_rho=S / sigma_rho,
        # z_rho_s=np.sign(S) * C / np.sqrt((1 + S * S + hx_pos * hy_pos) / (2 * n)),   # [2026-11-18 replaced: sigma_C named, sandwich option]
        z_rho_s=np.sign(S) * C / sigma_C,
        z_rho_Delta=r_delta / sigma_delta,
        # h_x=h_x, h_y=h_y, S=S, C=C, U=S - C, sigma_rho=sigma_rho,   # [2026-11-18 renamed: C -> rho_s]
        h_x=h_x, h_y=h_y, S=S, rho_s=C, U=S - C, sigma_rho=sigma_rho,
        A_s=C / sigma_rho, A_u=(S - C) / sigma_rho,
        c=np.sqrt(max((1 - h_x) * (1 - h_y), 0.)) * sigma_delta / sigma_rho,
        r_delta=r_delta)


def sister_arrays(table, genes, time_step):
    """Arrange a long table into per-gene sister arrays.

    table: DataFrame with clone_id, replicate (1 and 2), time_step and one column per gene.
    Returns (clone ids sorted, {gene: array of shape (N, 2)}) at `time_step`; raises ValueError unless every clone has both sisters.
    """
    rows = table[table["time_step"] == time_step].sort_values(["clone_id", "replicate"])
    n = rows["clone_id"].nunique()
    if len(rows) != 2 * n or rows["replicate"].nunique() != 2:
        raise ValueError(f"expected exactly two sisters (replicate 1 and 2) per clone at time step {time_step}")
    return rows["clone_id"].values[::2], {gene: rows[gene].values.reshape(n, 2) for gene in genes}


# def twin_stats_or_nan(x, y):   # [2026-11-18 replaced: variance option]
# def twin_stats_or_nan(x, y, variance="package", warn=True):   # [2026-11-22 replaced: exact default]
def twin_stats_or_nan(x, y, variance=DEFAULT_VARIANCE, warn=True):
    """Like twin_stats, but a gene without variance (no correlation defined) gives NaN for every statistic."""
    if x.std() == 0 or y.std() == 0:
        # return {name: np.nan for name in STAT_COLUMNS}   # [2026-11-18 replaced: sandwich also returns low_expression]
        # return {name: np.nan for name in STAT_COLUMNS} | ({"low_expression": True} if variance == "sandwich" else {})   # [2026-11-18 replaced: + sigma_C, sigma_D keys]
        # return {name: np.nan for name in STAT_COLUMNS} | ({"low_expression": True, "sigma_C": np.nan, "sigma_D": np.nan} if variance == "sandwich" else {})   # [2026-11-18 renamed: C -> rho_s]
        # return {name: np.nan for name in STAT_COLUMNS} | ({"low_expression": True, "sigma_rho_s": np.nan, "sigma_D": np.nan} if variance == "sandwich" else {})   # [2026-11-22 replaced: + exact keys]
        # return ({name: np.nan for name in STAT_COLUMNS} | ({"low_expression": True, "sigma_rho_s": np.nan, "sigma_D": np.nan} if variance == "sandwich" else {})
        #         | ({"sigma_D": np.nan, "n_eff": np.nan, "p_rho_Delta": np.nan, "B_rho_Delta": 0.0, "sigma_rho_s": np.nan} if variance == "exact" else {}))      [2026-12-03 replaced: sandwich removed]
        return ({name: np.nan for name in STAT_COLUMNS}
                | ({"sigma_D": np.nan, "n_eff": np.nan, "p_rho_Delta": np.nan, "B_rho_Delta": 0.0, "sigma_rho_s": np.nan} if variance == "exact" else {}))
    with np.errstate(all="ignore"):
        # return twin_stats(x, y)
        return twin_stats(x, y, variance, warn)


def _split_clones(clones, split, rng):
    """Random split of the clone ids into (twins at t_a, twins at t_b, cross group) in the proportions `split`."""
    order = rng.permutation(np.asarray(clones))
    fractions = np.asarray(split, dtype=float) / sum(split)
    n_a, n_b = int(len(order) * fractions[0]), int(len(order) * fractions[1])
    return order[:n_a], order[n_a:n_a + n_b], order[n_a + n_b:]


SCENARIOS = ("single_time_point", "multiple_time_points", "clones")
INFERENCE_SCENARIOS = {1: "nothing", 2: "regulation", 3: "regulation + heterogeneity", 4: "heterogeneity"}


def benjamini_hochberg(p):
    """Benjamini-Hochberg q-values of an array of p-values; NaN stays NaN and is not counted as a test."""
    p = np.atleast_1d(np.asarray(p, float))
    q = np.full(len(p), np.nan)
    defined = np.flatnonzero(~np.isnan(p))
    order = defined[np.argsort(p[defined])]
    ranked = len(order) * p[order] / np.arange(1, len(order) + 1)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def q_values_of_z_rho(z_rho):
    """BH q-values of z_rho: two-sided normal p-values ``2 * P(Z > |z_rho|)``, corrected over all pairs given (NaN excluded)."""
    return benjamini_hochberg(2 * norm.sf(np.abs(np.atleast_1d(np.asarray(z_rho, float)))))


# def q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr=0.05):   # [2026-11-22 replaced: optional p-values (exact variance: normal or shuffle p)]
def q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr=0.05, p_rho_Delta=None):
    """BH q-values of z_rho_Delta (two-sided normal p-values), corrected over the pairs whose z_rho passes BH (q_rho <= fdr);
    NaN for the other pairs (as Stage III of the TwinScore procedure: BH over the Stage I pairs).
    p_rho_Delta: [2026-11-22] p-values to use instead of the normal p (variance="exact": shuffle p for pairs with n_eff < N_EFF_MIN)."""
    z_rho_Delta = np.atleast_1d(np.asarray(z_rho_Delta, float))
    passing = q_values_of_z_rho(z_rho) <= fdr
    q = np.full(len(z_rho_Delta), np.nan)
    # q[passing] = benjamini_hochberg(2 * norm.sf(np.abs(z_rho_Delta[passing])))   # [2026-11-22 replaced]
    p = 2 * norm.sf(np.abs(z_rho_Delta)) if p_rho_Delta is None else np.atleast_1d(np.asarray(p_rho_Delta, float))
    q[passing] = benjamini_hochberg(p[passing])
    return q


# def classify_inference_scenario(z_rho, z_rho_s, z_rho_Delta, thresholds=(1.96, 2.326, 1.96), correction="none", fdr=0.05):   # [2026-11-22 replaced: + p_rho_Delta]
def classify_inference_scenario(z_rho, z_rho_s, z_rho_Delta, thresholds=(1.96, 2.326, 1.96), correction="none", fdr=0.05, p_rho_Delta=None):
    """Inference scenario (1-4) of each pair from its three z-scores (arrays or scalars); NaN in a needed z-score gives <NA>.

    Parameters
    ----------
    z_rho, z_rho_s, z_rho_Delta : float or array
        The three z-scores of each pair.
    thresholds : tuple of float
        (z_rho, z_rho_s, z_rho_Delta): ``|z|`` above the value counts as significant::

            z_rho not significant                                   -> 1 nothing
            z_rho significant, z_rho_s not significant              -> 2 regulation
            z_rho, z_rho_s and z_rho_Delta significant              -> 3 regulation + heterogeneity
            z_rho and z_rho_s significant, z_rho_Delta not          -> 4 heterogeneity

    correction : {"none", "bh"}
        - "none": every threshold as above (one pre-specified pair).
        - "bh": z_rho is significant when its Benjamini-Hochberg q-value over ALL pairs given is <= fdr; z_rho_Delta is
          significant when its BH q-value over the pairs whose z_rho is significant is <= fdr (thresholds[0] and
          thresholds[2] are not used); z_rho_s keeps its threshold. Use for many pairs at once (real data).
    fdr : float
        q-value cut-off of the "bh" correction.
    p_rho_Delta : float or array, optional
        [2026-11-22] p-values of z_rho_Delta to use instead of the normal p (variance="exact"): with "none", z_rho_Delta is significant
        when p_rho_Delta < 2 P(Z > thresholds[2]) (the same level as |z| > thresholds[2]); with "bh" they enter the BH.
    """
    z_rho, z_rho_s, z_rho_Delta = (np.atleast_1d(np.asarray(z, float)) for z in (z_rho, z_rho_s, z_rho_Delta))
    # [2026-10-23 replaced: z_rho can be tested with BH]
    # sig_rho, sig_s, sig_delta = np.abs(z_rho) > thresholds[0], np.abs(z_rho_s) > thresholds[1], np.abs(z_rho_delta) > thresholds[2]
    if correction not in ("none", "bh"):
        raise ValueError('correction must be "none" or "bh"')
    # [2026-10-23 replaced: z_rho_delta also tested with BH]
    # sig_rho = (q_values_of_z_rho(z_rho) <= fdr) if correction == "bh" else (np.abs(z_rho) > thresholds[0])
    # sig_s, sig_delta = np.abs(z_rho_s) > thresholds[1], np.abs(z_rho_delta) > thresholds[2]
    sig_s = np.abs(z_rho_s) > thresholds[1]
    if correction == "bh":
        sig_rho = q_values_of_z_rho(z_rho) <= fdr
        # sig_delta = q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr) <= fdr          # NaN (z_rho not significant) -> False, not used   # [2026-11-22 replaced]
        sig_delta = q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr, p_rho_Delta) <= fdr   # NaN (z_rho not significant) -> False, not used
    else:
        # sig_rho, sig_delta = np.abs(z_rho) > thresholds[0], np.abs(z_rho_Delta) > thresholds[2]   # [2026-11-22 replaced: + p_rho_Delta]
        sig_rho = np.abs(z_rho) > thresholds[0]
        if p_rho_Delta is None:
            sig_delta = np.abs(z_rho_Delta) > thresholds[2]
        else:
            sig_delta = np.atleast_1d(np.asarray(p_rho_Delta, float)) < 2 * norm.sf(thresholds[2])
    scenario = np.where(~sig_rho, 1, np.where(~sig_s, 2, np.where(sig_delta, 3, 4)))
    undefined = np.isnan(z_rho) | (sig_rho & np.isnan(z_rho_s)) | (sig_rho & sig_s & np.isnan(z_rho_Delta))
    result = pd.array(scenario, dtype="Int64")
    result[undefined] = pd.NA
    return result


# [2026-10-23 replaced: correction (BH on z_rho) added]
# def infer_with_twinfer(table, genes, time_points=None, scenario="auto", seed=101010, split=(1, 1, 2),
#                        regulators=None, targets=None, chunk_x=100, chunk_y=300, z_thresholds=(1.96, 2.326, 1.96), n_permutations=1000):
# [2026-10-23 replaced: cross_correlation_pairs added]
#                        correction="auto", fdr=0.05):
# [2026-10-24 replaced: save_to added]
#                        correction="auto", fdr=0.05, cross_correlation_pairs="all"):
def save_result(result, path, settings=None):
    """Write a result table to `path` (format from the extension: .csv, .csv.gz, .tsv, .tsv.gz or .parquet; folders are created).
    With `settings` (a dict), also write them to <path without extension>_settings.json. Returns the paths written."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    name = os.path.basename(path)
    if name.endswith(".parquet"):
        result.to_parquet(path, index=False)
    elif name.endswith((".tsv", ".tsv.gz")):
        result.to_csv(path, sep="\t", index=False)
    elif name.endswith((".csv", ".csv.gz")):
        result.to_csv(path, index=False)
    else:
        raise ValueError("save_to must end in .csv, .csv.gz, .tsv, .tsv.gz or .parquet")
    written = [path]
    if settings is not None:
        stem = name
        for extension in (".csv.gz", ".tsv.gz", ".parquet", ".csv", ".tsv"):
            if stem.endswith(extension):
                stem = stem[: -len(extension)]
                break
        settings_path = os.path.join(folder, stem + "_settings.json")
        with open(settings_path, "w") as handle:
            json.dump(settings, handle, indent=2, default=str)
        written.append(settings_path)
    return written


def infer_with_twinfer(table, genes, time_points=None, scenario="auto", seed=101010, split=(1, 1, 2),
                       regulators=None, targets=None, chunk_x=100, chunk_y=300, z_thresholds=(1.96, 2.326, 1.96), n_permutations=1000,
                       correction="auto", fdr=0.05, cross_correlation_pairs="all", save_to=None, variance=DEFAULT_VARIANCE,
                       include_singletons=False, max_shuffles=SHUFFLE_MAX):   # [2026-11-22] variance default "package" -> "exact"; include_singletons, max_shuffles added
    """Score gene pairs with the covariance decomposition (and the cross-time correlation when there are several time points).

    Parameters
    ----------
    table : pandas.DataFrame
        Twin-pair scenarios: clone_id, replicate (1 and 2 = the two sisters), time_step and one column per gene.
        "clones" scenario (real data): one row per cell with clone_id, the genes (values used as given, e.g. CP10k) and
        optionally time_step.
    genes : list of str
        Gene columns. Pairs (X, Y) with X before Y in the list are scored; in the "clones" scenario regulators x targets
        are scored instead when given.
    time_points : list, optional
        Time steps to use. Twin-pair scenarios: one value -> "single_time_point", several -> "multiple_time_points".
        "clones": optional, selects the single time step of the cells.
    scenario : str
        "auto" (default: "clones" when the table has no replicate column, otherwise by the number of time points) or one of SCENARIOS.
    seed, split : int, tuple
        Random split of the clones for "multiple_time_points": seed and proportions of (twins at t_a, twins at t_b, cross group).
    regulators, targets, chunk_x, chunk_y : list of str, list of str, int, int
        "clones" only: gene lists of the pairs to score and the block sizes of the computation.
    z_thresholds : tuple of float
        (z_rho, z_rho_s, z_rho_Delta) significance thresholds of `classify_inference_scenario` (adds the column inference_scenario).
    n_permutations : int
        "multiple_time_points": permutations of the cross group for the p-value of delta = ``|rho_dag_xy| - |rho_dag_yx|``; each null
        value is built the same way from the permuted correlations, ``p = (1 + #{|null| >= |delta|}) / (n + 1)``.
    correction, fdr : {"auto", "bh", "none"}, float
        Multiple testing of z_rho in the inference scenario: "bh" = Benjamini-Hochberg over all pairs of the result, z_rho
        significant when q_rho <= fdr, and z_rho_Delta BH over the pairs with significant z_rho, significant when q_rho_Delta <= fdr
        (adds the columns q_rho, q_rho_Delta; with several time points with the suffix _ta / _tb); "none" = the ``|z|`` thresholds.
        "auto" (default): "bh" for the "clones" scenario (real data, many pairs), "none" for the twin-pair scenarios (one pre-specified
        pair per simulated system). z_rho_s always uses its threshold.
    cross_correlation_pairs : {"all", "significant_rho", "regulation"}
        "multiple_time_points": which gene pairs get the cross-time correlation (z_dag_xy, z_dag_yx, delta, p_delta):
        "all" (default) every pair; "significant_rho" pairs whose z_rho is significant at t_b; "regulation" pairs in inference scenario
        2 or 3 at t_b. The other pairs get NaN in these columns (and skip the permutations).
    variance : {"exact", "package"}
        How the standard deviations of the z-scores are computed (see "Variance" in the module header). [2026-11-22] "exact" (default):
        package SDs for rho and rho_s, the exact within-clone SD for rho_Delta with n_eff and p_rho_Delta (normal if n_eff >= N_EFF_MIN,
        else exact shuffle p), the exact re-pairing SD for rho_dag, and z_dir with several time points. "package": the formulas of the module
        header (the default before 2026-11-22). [2026-12-03] "sandwich" (data-based SDs, added 2026-11-18) removed.
    include_singletons : bool
        [2026-11-22] False (default): z_rho and every other statistic use only cells of clones with >= 2 cells (ranked among themselves);
        with several time points the cross-group sisters no longer enter the statistics at t_a / t_b. True: singletons (and the cross-group
        sisters) enter the ranks and z_rho as before 2026-11-22 (more power for Stage I when most cells are singletons).
    max_shuffles : int
        [2026-11-22] "exact": cap of the adaptive within-clone shuffles for z_rho_Delta of pairs with n_eff < N_EFF_MIN (default 1e5, p floor ~1e-5).
    save_to : str, optional
        Path to save the result table (.csv, .csv.gz, .tsv, .tsv.gz or .parquet). The settings of the call (genes, time points,
        scenario, split, seed, thresholds, correction, permutations, cross-correlation pairs, date) are written next to it as
        <name>_settings.json. See `save_result`.

    Returns
    -------
    pandas.DataFrame
        One row per gene pair (and time pair). Columns: gene_x, gene_y, t_a, [t_b,] the N of each group and the
        statistics. One time point: STAT_COLUMNS. Several time points: for each of t_a and t_b (suffix _ta / _tb) the clone-size statistics
        (rho, S, rho_s, U, rho_Delta, h_x, h_y, sigma_rho, sigma_rho_s, sigma_D, z_rho, z_rho_s, z_rho_Delta) of ALL cells measured at that time:
        z_rho uses the twin pairs of that group (N_a / N_b, each a clone of 2) and the cross-group sister measured then (N_cross singletons),
        N_clones_ta / N_clones_tb in total; z_rho_s and z_rho_Delta use the twin pairs. Then rho_dag_xy, rho_dag_yx, z_dag_xy, z_dag_yx,
        delta (= |rho_dag_xy| - |rho_dag_yx| = gamma: > 0 = X -> Y stronger, < 0 = Y -> X stronger), z_gamma (delta minus the mean of its
        permutation null, divided by the null's standard deviation; only for pairs in inference scenario 3 at t_b, NaN otherwise) and p_delta (its two-sided permutation
        p-value, null built from the absolute correlations). Clones: rho, S, rho_s, U, rho_Delta, h_x, h_y, sigma_rho, sigma_rho_s, sigma_D,
        z_rho, z_rho_s, z_rho_Delta. Every scenario adds inference_scenario (q_rho, q_rho_Delta with correction="bh").
        A gene without variance gives NaN in the statistics of its pairs (and in the cross-time columns, including p_delta).
    """
    if save_to is not None:
        if not str(save_to).endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".parquet")):
            raise ValueError("save_to must end in .csv, .csv.gz, .tsv, .tsv.gz or .parquet")
        # result = infer_with_twinfer(table, genes, time_points, scenario, seed, split, regulators, targets, chunk_x, chunk_y, z_thresholds,
        #                             n_permutations, correction, fdr, cross_correlation_pairs)   # [2026-11-18 replaced: variance option]
        # result = infer_with_twinfer(table, genes, time_points, scenario, seed, split, regulators, targets, chunk_x, chunk_y, z_thresholds,
        #                             n_permutations, correction, fdr, cross_correlation_pairs, variance=variance)   # [2026-11-22 replaced: + include_singletons]
        result = infer_with_twinfer(table, genes, time_points, scenario, seed, split, regulators, targets, chunk_x, chunk_y, z_thresholds,
                                    n_permutations, correction, fdr, cross_correlation_pairs, variance=variance, include_singletons=include_singletons,
                                    max_shuffles=max_shuffles)
        settings = dict(genes=list(genes), time_points=None if time_points is None else list(time_points), scenario=scenario, seed=seed,
                        split=list(split), regulators=None if regulators is None else list(regulators),
                        targets=None if targets is None else list(targets), z_thresholds=list(z_thresholds), n_permutations=n_permutations,
                        correction=correction, fdr=fdr, cross_correlation_pairs=cross_correlation_pairs, variance=variance,
                        include_singletons=include_singletons, max_shuffles=max_shuffles, n_rows=len(result),
                        saved=datetime.now().isoformat(timespec="seconds"))
        save_result(result, save_to, settings)
        return result
    if scenario == "auto":
        scenario = "clones" if "replicate" not in table.columns else ("single_time_point" if len(time_points) == 1 else "multiple_time_points")
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if correction == "auto":
        correction = "bh" if scenario == "clones" else "none"
    if correction not in ("none", "bh"):
        raise ValueError('correction must be "auto", "none" or "bh"')
    _check_variance(variance)
    if cross_correlation_pairs not in ("all", "significant_rho", "regulation"):
        raise ValueError('cross_correlation_pairs must be "all", "significant_rho" or "regulation"')
    if not table.columns.is_unique:
        raise ValueError("the table has duplicate column names: " + ", ".join(sorted(set(table.columns[table.columns.duplicated()]))))
    for label, names in (("genes", genes), ("regulators", regulators), ("targets", targets)):
        if names is not None and len(set(names)) != len(list(names)):
            raise ValueError(f"duplicate names in {label}: " + ", ".join(sorted({n for n in names if list(names).count(n) > 1})))
    # low_genes = set()      [2026-12-03 removed: expression check of the sandwich variance]
    # if variance == "sandwich":                                       # [2026-11-18] expression check of the cells used
        # cells_used = table if time_points is None or "time_step" not in table.columns else table[table["time_step"].isin(list(time_points))]
        # names = list(dict.fromkeys(list(genes) + list(regulators or []) + list(targets or [])))
        # low_genes = _warn_low_expression(names, expressed_fraction(cells_used[names].to_numpy(float)))
    if scenario == "clones":
        # [2026-10-23 replaced: correction (BH on z_rho) added]
        # return _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds)
        # return _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction, fdr)   # [2026-11-18 replaced: variance]
        # frame = _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction, fdr, variance)   # [2026-11-22 replaced]
        frame = _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction, fdr, variance, include_singletons,
                              max_shuffles)
        # return _flag_low_expression(frame, low_genes, variance)      [2026-12-03 replaced: sandwich removed]
        return frame
    if time_points is None:
        raise ValueError("time_points is required for twin-pair tables")
    time_points = sorted(time_points)
    rows = []
    if len(time_points) == 1:
        clones, data = sister_arrays(table, genes, time_points[0])
        for gx, gy in combinations(genes, 2):
            # rows.append(dict(gene_x=gx, gene_y=gy, t_a=time_points[0], N=len(clones), **twin_stats_or_nan(data[gx], data[gy])))   # [2026-11-18 replaced: variance]
            rows.append(dict(gene_x=gx, gene_y=gy, t_a=time_points[0], N=len(clones), **twin_stats_or_nan(data[gx], data[gy], variance, warn=False)))   # warned once above
        frame = pd.DataFrame(rows)
        # [2026-10-23 replaced: correction (BH on z_rho) added]
        # frame["inference_scenario"] = classify_inference_scenario(frame.z_rho, frame.z_rho_s, frame.z_rho_delta, z_thresholds)
        # return frame
        p_Delta = frame["p_rho_Delta"] if "p_rho_Delta" in frame else None          # [2026-11-22] exact: p of z_rho_Delta
        if correction == "bh":
            frame["q_rho"] = q_values_of_z_rho(frame.z_rho)
            # frame["q_rho_Delta"] = q_values_of_z_rho_Delta(frame.z_rho_Delta, frame.z_rho, fdr)   # [2026-11-22 replaced: + p]
            frame["q_rho_Delta"] = q_values_of_z_rho_Delta(frame.z_rho_Delta, frame.z_rho, fdr, p_Delta)
        # frame["inference_scenario"] = classify_inference_scenario(frame.z_rho, frame.z_rho_s, frame.z_rho_Delta, z_thresholds, correction, fdr)   # [2026-11-22 replaced: + p]
        frame["inference_scenario"] = classify_inference_scenario(frame.z_rho, frame.z_rho_s, frame.z_rho_Delta, z_thresholds, correction, fdr, p_Delta)
        # return frame   # [2026-11-18 replaced: expression flag of the sandwich variance]
        # return _flag_low_expression(frame.drop(columns=["low_expression"], errors="ignore"), low_genes, variance)      [2026-12-03 replaced: sandwich removed]
        return frame

    # [2026-10-23 replaced: cross-time correlations can be limited to chosen pairs (cross_correlation_pairs); two passes]
    # for t_a, t_b in combinations(time_points, 2):
    #     rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    #     rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    #     both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    #     rng = np.random.RandomState(seed)
    #     twins_a, twins_b, cross = _split_clones(both, split, rng)
    #     sister_a = rng.randint(1, 3, len(cross))                    # which sister is measured at t_a; the other one at t_b
    #     perm_rng = np.random.RandomState(seed + 1)
    #     for gx, gy in combinations(genes, 2):
    #         _, data_a = sister_arrays(table[table["clone_id"].isin(twins_a)], [gx, gy], t_a)
    #         _, data_b = sister_arrays(table[table["clone_id"].isin(twins_b)], [gx, gy], t_b)
    #         stats_a, stats_b = twin_stats_or_nan(data_a[gx], data_a[gy]), twin_stats_or_nan(data_b[gx], data_b[gy])
    #         at_a = lambda gene: rows_a[gene].reindex(list(zip(cross, sister_a))).values
    #         at_b = lambda gene: rows_b[gene].reindex(list(zip(cross, 3 - sister_a))).values
    #         ranks = lambda v: (lambda r: r - r.mean())(average_rank(v))
    #         xa, ya, xb, yb = ranks(at_a(gx)), ranks(at_a(gy)), ranks(at_b(gx)), ranks(at_b(gy))      # centred ranks, cross group
    #         norm_xy, norm_yx = np.sqrt((xa ** 2).sum() * (yb ** 2).sum()), np.sqrt((ya ** 2).sum() * (xb ** 2).sum())
    #         rho_xy, rho_yx = (xa * yb).sum() / norm_xy, (ya * xb).sum() / norm_yx
    #         delta = rho_xy - rho_yx
    #         null = np.empty(n_permutations)                          # permute which t_b measurement pairs with which t_a measurement
    #         for k in range(n_permutations):
    #             perm = perm_rng.permutation(len(cross))
    #             null[k] = (xa * yb[perm]).sum() / norm_xy - (ya * xb[perm]).sum() / norm_yx
    #         p_delta = (1 + np.sum(np.abs(null) >= abs(delta))) / (n_permutations + 1)
    #         row = dict(gene_x=gx, gene_y=gy, t_a=t_a, t_b=t_b, N_a=len(twins_a), N_b=len(twins_b), N_cross=len(cross))
    #         row.update({f"{name}_ta": value for name, value in stats_a.items()})
    #         row.update({f"{name}_tb": value for name, value in stats_b.items()})
    #         row.update(rho_dag_xy=rho_xy, rho_dag_yx=rho_yx, z_dag_xy=rho_xy * np.sqrt(len(cross) - 1), z_dag_yx=rho_yx * np.sqrt(len(cross) - 1),
    #                    delta=delta, p_delta=p_delta)
    #         rows.append(row)
    # frame = pd.DataFrame(rows)
    # for suffix in ("ta", "tb"):
    #     # [2026-10-23 replaced: correction (BH on z_rho) added]
    #     # frame[f"inference_scenario_{suffix}"] = classify_inference_scenario(frame[f"z_rho_{suffix}"], frame[f"z_rho_s_{suffix}"], frame[f"z_rho_delta_{suffix}"], z_thresholds)
    #     if correction == "bh":
    #         frame[f"q_rho_{suffix}"] = q_values_of_z_rho(frame[f"z_rho_{suffix}"])
    #         frame[f"q_rho_delta_{suffix}"] = q_values_of_z_rho_delta(frame[f"z_rho_delta_{suffix}"], frame[f"z_rho_{suffix}"], fdr)
    #     frame[f"inference_scenario_{suffix}"] = classify_inference_scenario(frame[f"z_rho_{suffix}"], frame[f"z_rho_s_{suffix}"], frame[f"z_rho_delta_{suffix}"],
    #                                                                         z_thresholds, correction, fdr)
    # return frame
    # [2026-10-24 replaced: the statistics at t_a and t_b now use ALL cells measured at that time (the twin pairs of that group plus the
    #  cross-group sister measured then, as singletons), with the clone-size statistics: z_rho over all of them, z_rho_s and z_rho_Delta
    #  from the twin pairs. Previously only the twin pairs of each group were used (twin_stats).]
    # contexts, rows = {}, []
    # for t_a, t_b in combinations(time_points, 2):                   # pass 1: twin statistics of every pair at t_a and t_b
    #     rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    #     rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    #     both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    #     rng = np.random.RandomState(seed)
    #     twins_a, twins_b, cross = _split_clones(both, split, rng)
    #     sister_a = rng.randint(1, 3, len(cross))                    # which sister is measured at t_a; the other one at t_b
    #     contexts[(t_a, t_b)] = (rows_a, rows_b, cross, sister_a)
    #     for gx, gy in combinations(genes, 2):
    #         _, data_a = sister_arrays(table[table["clone_id"].isin(twins_a)], [gx, gy], t_a)
    #         _, data_b = sister_arrays(table[table["clone_id"].isin(twins_b)], [gx, gy], t_b)
    #         stats_a, stats_b = twin_stats_or_nan(data_a[gx], data_a[gy]), twin_stats_or_nan(data_b[gx], data_b[gy])
    #         row = dict(gene_x=gx, gene_y=gy, t_a=t_a, t_b=t_b, N_a=len(twins_a), N_b=len(twins_b), N_cross=len(cross))
    #         row.update({f"{name}_ta": value for name, value in stats_a.items()})
    #         row.update({f"{name}_tb": value for name, value in stats_b.items()})
    #         rows.append(row)
    # frame = pd.DataFrame(rows)
    contexts, rows = {}, []
    twins_of_tb = {}                                                 # [2026-11-22]
    pair_index = list(combinations(range(len(genes)), 2))
    for t_a, t_b in combinations(time_points, 2):                   # pass 1: statistics of every pair at t_a and t_b
        rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
        rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
        both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
        rng = np.random.RandomState(seed)
        twins_a, twins_b, cross = _split_clones(both, split, rng)
        sister_a = rng.randint(1, 3, len(cross))                    # which sister is measured at t_a; the other one at t_b
        contexts[(t_a, t_b)] = (rows_a, rows_b, cross, sister_a)
        twins_of_tb[(t_a, t_b)] = twins_b                              # [2026-11-22] for the z_dir covariance (shared clones)
        stats = {}
        for suffix, rows_t, twins, cross_sister in (("ta", rows_a, twins_a, sister_a), ("tb", rows_b, twins_b, 3 - sister_a)):
            # all cells measured at this time: both sisters of its twin pairs (clones of 2) + one sister of each cross pair (singletons)
            # measured = list(zip(np.repeat(twins, 2), np.tile([1, 2], len(twins)))) + list(zip(cross, cross_sister))   # [2026-11-22 replaced: twins only by default]
            measured = list(zip(np.repeat(twins, 2), np.tile([1, 2], len(twins)))) + (list(zip(cross, cross_sister)) if include_singletons else [])
            cells = rows_t.reindex(measured)
            values = cells[list(genes)].to_numpy(float)
            with np.errstate(all="ignore"):
                # stats[suffix] = clone_twin_stats_matrix(values, values, cells.index.get_level_values(0).to_numpy())   # [2026-11-18 replaced: variance]
                # stats[suffix] = clone_twin_stats_matrix(values, values, cells.index.get_level_values(0).to_numpy(), variance=variance)   # [2026-11-22 replaced]
                stats[suffix] = clone_twin_stats_matrix(values, values, cells.index.get_level_values(0).to_numpy(), variance=variance,
                                                        include_singletons=True, shuffle_seed=seed, max_shuffles=max_shuffles)   # the cells are chosen above
            constant = values.std(axis=0) == 0                       # a gene without variance: no correlation defined
            for key in stats[suffix]:
                stats[suffix][key] = np.where(constant[:, None] | constant[None, :], np.nan, stats[suffix][key])
        for i, j in pair_index:
            row = dict(gene_x=genes[i], gene_y=genes[j], t_a=t_a, t_b=t_b, N_a=len(twins_a), N_b=len(twins_b), N_cross=len(cross),
                       # N_clones_ta=len(twins_a) + len(cross), N_clones_tb=len(twins_b) + len(cross))   # [2026-11-22 replaced: twins only by default]
                       N_clones_ta=len(twins_a) + (len(cross) if include_singletons else 0), N_clones_tb=len(twins_b) + (len(cross) if include_singletons else 0))
            for suffix in ("ta", "tb"):
                row.update({f"{name}_{suffix}": float(matrix[i, j]) for name, matrix in stats[suffix].items()})
            rows.append(row)
    frame = pd.DataFrame(rows)
    stat_columns = list(frame.columns)
    for suffix in ("ta", "tb"):
        p_Delta = frame[f"p_rho_Delta_{suffix}"] if f"p_rho_Delta_{suffix}" in frame else None   # [2026-11-22] exact: p of z_rho_Delta
        if correction == "bh":
            frame[f"q_rho_{suffix}"] = q_values_of_z_rho(frame[f"z_rho_{suffix}"])
            # frame[f"q_rho_Delta_{suffix}"] = q_values_of_z_rho_Delta(frame[f"z_rho_Delta_{suffix}"], frame[f"z_rho_{suffix}"], fdr)   # [2026-11-22 replaced: + p]
            frame[f"q_rho_Delta_{suffix}"] = q_values_of_z_rho_Delta(frame[f"z_rho_Delta_{suffix}"], frame[f"z_rho_{suffix}"], fdr, p_Delta)
        # frame[f"inference_scenario_{suffix}"] = classify_inference_scenario(frame[f"z_rho_{suffix}"], frame[f"z_rho_s_{suffix}"], frame[f"z_rho_Delta_{suffix}"],
        #                                                                     z_thresholds, correction, fdr)   # [2026-11-22 replaced: + p]
        frame[f"inference_scenario_{suffix}"] = classify_inference_scenario(frame[f"z_rho_{suffix}"], frame[f"z_rho_s_{suffix}"], frame[f"z_rho_Delta_{suffix}"],
                                                                            z_thresholds, correction, fdr, p_Delta)
    if cross_correlation_pairs == "all":
        chosen = np.ones(len(frame), dtype=bool)
    elif cross_correlation_pairs == "significant_rho":
        chosen = (frame["q_rho_tb"] <= fdr).to_numpy() if correction == "bh" else (np.abs(frame["z_rho_tb"]) > z_thresholds[0]).to_numpy()
    else:                                                            # "regulation": scenario 2 or 3 at t_b
        chosen = frame["inference_scenario_tb"].isin([2, 3]).fillna(False).to_numpy(dtype=bool)
    # [2026-11-01 replaced: z_gamma added (z-score of delta against its permutation null)]
    # cross_columns = ["rho_dag_xy", "rho_dag_yx", "z_dag_xy", "z_dag_yx", "delta", "p_delta"]
    cross_columns = ["rho_dag_xy", "rho_dag_yx", "z_dag_xy", "z_dag_yx", "delta", "p_delta", "z_gamma"]
    # if variance == "sandwich":                                       # [2026-11-18] sandwich SDs of rho_dag and the direction test      [2026-12-03 removed: sandwich variance]
        # cross_columns += ["sigma_dag_xy", "sigma_dag_yx", "z_dir_xy", "z_dir_yx"]
    if variance == "exact":                                          # [2026-11-22] exact re-pairing SD of rho_dag, z_dir with covariance
        cross_columns += ["sigma_dag_xy", "sigma_dag_yx", "cov_dir_xy", "cov_dir_yx", "z_dir_xy", "z_dir_yx"]
    for column in cross_columns:
        frame[column] = np.nan
    ranks = lambda v: (lambda r: r - r.mean())(average_rank(v))
    for (t_a, t_b), (rows_a, rows_b, cross, sister_a) in contexts.items():   # pass 2: cross-time correlation of the chosen pairs
        perm_rng = np.random.RandomState(seed + 1)
        at_a = lambda gene: rows_a[gene].reindex(list(zip(cross, sister_a))).values
        at_b = lambda gene: rows_b[gene].reindex(list(zip(cross, 3 - sister_a))).values
        for i in np.flatnonzero(chosen & (frame["t_a"] == t_a).to_numpy() & (frame["t_b"] == t_b).to_numpy()):
            gx, gy = frame.at[i, "gene_x"], frame.at[i, "gene_y"]
            xa, ya, xb, yb = ranks(at_a(gx)), ranks(at_a(gy)), ranks(at_b(gx)), ranks(at_b(gy))      # centred ranks, cross group
            norm_xy, norm_yx = np.sqrt((xa ** 2).sum() * (yb ** 2).sum()), np.sqrt((ya ** 2).sum() * (xb ** 2).sum())
            # [2026-10-24 added: a gene without variance in the cross group has no cross-time correlation; before, its p_delta came out as
            #  1 / (n_permutations + 1) because every comparison with NaN is False. The permutations are still drawn so that the random
            #  stream, and with it the p_delta of every other pair, is unchanged.]
            if norm_xy == 0 or norm_yx == 0:
                for k in range(n_permutations):
                    perm_rng.permutation(len(cross))
                continue
            rho_xy, rho_yx = (xa * yb).sum() / norm_xy, (ya * xb).sum() / norm_yx
            # [2026-10-24 replaced: delta compares the magnitudes |rho_dag|, so that a repression (negative rho_dag) points the same way
            #  as an activation; the null is built from absolute correlations too (same permutations, same seed)]
            # delta = rho_xy - rho_yx
            # null = np.empty(n_permutations)                          # permute which t_b measurement pairs with which t_a measurement
            # for k in range(n_permutations):
            #     perm = perm_rng.permutation(len(cross))
            #     null[k] = (xa * yb[perm]).sum() / norm_xy - (ya * xb[perm]).sum() / norm_yx
            delta = abs(rho_xy) - abs(rho_yx)
            null = np.empty(n_permutations)                          # permute which t_b measurement pairs with which t_a measurement
            for k in range(n_permutations):
                perm = perm_rng.permutation(len(cross))
                null[k] = abs((xa * yb[perm]).sum() / norm_xy) - abs((ya * xb[perm]).sum() / norm_yx)
            p_delta = (1 + np.sum(np.abs(null) >= abs(delta))) / (n_permutations + 1)
            # z_gamma: the signed asymmetry delta (gamma = |rho_dag_xy| - |rho_dag_yx|) z-scored against the permutation null (> 0 favours X -> Y);
            # only for pairs in inference scenario 3 at t_b (regulation + heterogeneity, where both cross-time correlations can be significant
            # for a single edge); NaN for every other pair, with fewer than 2 permutations, or with a null without spread
            null_sd = null.std(ddof=1) if n_permutations > 1 else 0.
            # z_gamma = (delta - null.mean()) / null_sd if (null_sd > 0 and frame.at[i, "inference_scenario_tb"] == 3) else np.nan   # [2026-11-01 replaced: a missing scenario label (NA) made the condition ambiguous]
            in_scenario_3 = bool(pd.notna(frame.at[i, "inference_scenario_tb"]) and frame.at[i, "inference_scenario_tb"] == 3)
            z_gamma = (delta - null.mean()) / null_sd if (null_sd > 0 and in_scenario_3) else np.nan
            # frame.loc[i, cross_columns] = [rho_xy, rho_yx, rho_xy * np.sqrt(len(cross) - 1), rho_yx * np.sqrt(len(cross) - 1), delta, p_delta]
            # [2026-11-18 replaced: variance option (sandwich SD of rho_dag, direction test z_dir)]
#           frame.loc[i, cross_columns] = [rho_xy, rho_yx, rho_xy * np.sqrt(len(cross) - 1), rho_yx * np.sqrt(len(cross) - 1), delta, p_delta, z_gamma]
            values = [rho_xy, rho_yx, rho_xy * np.sqrt(len(cross) - 1), rho_yx * np.sqrt(len(cross) - 1), delta, p_delta, z_gamma]
            # if variance == "sandwich":      [2026-12-03 removed: sandwich variance]
                # sd_xy, sd_yx = _sandwich_sd_of_correlation(xa, yb), _sandwich_sd_of_correlation(ya, xb)
                # if _low_expressed(at_a(gx), at_a(gy), at_b(gx), at_b(gy)):   # [2026-11-19] low expression in the cross cells: package SD
                    # sd_xy = sd_yx = 1 / np.sqrt(len(cross) - 1)
                # # sd_C = frame.at[i, "sigma_C_tb"]   # [2026-11-18 renamed: C -> rho_s]
                # sd_C = frame.at[i, "sigma_rho_s_tb"]
                # # c_tb = abs(frame.at[i, "C_tb"])   # [2026-11-18 renamed: C -> rho_s]
                # c_tb = abs(frame.at[i, "rho_s_tb"])
                # values[2], values[3] = rho_xy / sd_xy, rho_yx / sd_yx
                # values += [sd_xy, sd_yx, (abs(rho_xy) - c_tb) / np.sqrt(sd_xy ** 2 + sd_C ** 2), (abs(rho_yx) - c_tb) / np.sqrt(sd_yx ** 2 + sd_C ** 2)]
            if variance == "exact":
                # exact re-pairing SD of rho_dag: sqrt(V V' / (m - 1)) with V, V' the variances of the standardised cross-group ranks = 1,
                # i.e. 1 / sqrt(N_cross - 1) (= the package value; z_dag unchanged)
                sd_dag = 1 / np.sqrt(len(cross) - 1)
                cov_xy = jackknife_covariance_rho_dag_rho_s(cross, None, twins_of_tb[(t_a, t_b)], None)   # 0: cross group and twins at t_b are different clones
                cov_yx = cov_xy
                rs_tb, sd_rs = frame.at[i, "rho_s_tb"], frame.at[i, "sigma_rho_s_tb"]
                values += [sd_dag, sd_dag, cov_xy, cov_yx, z_dir(rho_xy, rs_tb, sd_dag, sd_rs, cov_xy), z_dir(rho_yx, rs_tb, sd_dag, sd_rs, cov_yx)]
            frame.loc[i, cross_columns] = values
    # return frame[stat_columns + cross_columns + [c for c in frame.columns if c not in stat_columns + cross_columns]]   # [2026-11-18 replaced: expression flag]
    # return _flag_low_expression(frame[stat_columns + cross_columns + [c for c in frame.columns if c not in stat_columns + cross_columns]], low_genes, variance)      [2026-12-03 replaced: sandwich removed]
    return frame[stat_columns + cross_columns + [c for c in frame.columns if c not in stat_columns + cross_columns]]


def jackknife_covariance_rho_dag_rho_s(cross_clones, cross_terms, twin_clones, twin_terms):
    """[2026-11-22] Delete-one-clone jackknife covariance of rho_dag (cross clones) and rho_s (twin clones at t_b), for z_dir.

    rho_dag = sum_c ab_c / sqrt(sum_c aa_c sum_c bb_c) over the cross clones and rho_s = sum_c cxy_c / sqrt(sum_c mx_c sum_c my_c) over the
    twin clones (per-clone sums of centred ranks, ranks fixed). Deleting clone c removes its terms from whichever estimate it is in; over the
    union of the clones Cov = (n - 1) / n sum_c (rho_dag(-c) - mean)(rho_s(-c) - mean).
    The two estimates covary only through clones that are in BOTH sets; when there is none (e.g. the random split of infer_with_twinfer,
    where the cross group and the twin pairs at t_b are different clones and, with include_singletons=False, rho_s is ranked without the
    cross cells) the estimates are independent by design and 0.0 is returned without computing.
    cross_terms = (ab, aa, bb), twin_terms = (cxy, mx, my): arrays aligned with cross_clones / twin_clones.
    """
    cross_clones, twin_clones = np.asarray(cross_clones), np.asarray(twin_clones)
    if len(np.intersect1d(cross_clones, twin_clones)) == 0:
        return 0.0
    if cross_terms is None or twin_terms is None:
        raise ValueError("the cross clones and the twin clones overlap: cross_terms and twin_terms are needed for the covariance")
    union = np.union1d(cross_clones, twin_clones)
    ab, aa, bb = (pd.Series(np.asarray(v, float), index=cross_clones).reindex(union, fill_value=0.0).to_numpy() for v in cross_terms)
    cxy, mx, my = (pd.Series(np.asarray(v, float), index=twin_clones).reindex(union, fill_value=0.0).to_numpy() for v in twin_terms)
    dag = (ab.sum() - ab) / np.sqrt((aa.sum() - aa) * (bb.sum() - bb))
    rs = (cxy.sum() - cxy) / np.sqrt((mx.sum() - mx) * (my.sum() - my))
    n = len(union)
    return float((n - 1) / n * ((dag - dag.mean()) * (rs - rs.mean())).sum())


def z_dir(rho_dag, rho_s, sd_dag, sd_rho_s, cov=0.0):
    """[2026-11-22] Direction test z_dir = (|rho_dag| - |rho_s|) / sqrt(sd_dag^2 + sd_rho_s^2 - 2 sign(rho_dag) sign(rho_s) cov)
    (Var(|A| - |B|) to first order; cov from jackknife_covariance_rho_dag_rho_s, 0 when the clone sets are disjoint)."""
    var = sd_dag ** 2 + sd_rho_s ** 2 - 2 * np.sign(rho_dag) * np.sign(rho_s) * cov
    return (np.abs(rho_dag) - np.abs(rho_s)) / np.sqrt(var)


# def _flag_low_expression(frame, low_genes, variance):      [2026-12-03 removed with the sandwich variance (_flag_low_expression, _sandwich_sd_of_correlation)]
    # """[2026-11-18] Sandwich variance: column low_expression = gene_x or gene_y expressed in fewer than MIN_EXPRESSED_FRACTION of the cells."""
    # if variance == "sandwich":
        # frame = frame.copy()                                         # (a slice of the result: avoid pandas' chained-assignment warning)
        # frame["low_expression"] = frame["gene_x"].isin(low_genes) | frame["gene_y"].isin(low_genes)
    # return frame
# 
# 
# def _sandwich_sd_of_correlation(a, b):
    # """[2026-11-18] Sandwich SD of the correlation of two arrays of centred ranks of independent units (one value each)."""
    # x, y = a / np.sqrt((a ** 2).mean()), b / np.sqrt((b ** 2).mean())
    # r = (x * y).mean()
    # u = x * y - r * (x ** 2 + y ** 2) / 2
    # return np.sqrt(u.var(ddof=1) / len(u))
# 
# 
# # ---------------------------------------------------------------------------- clones of any size, singletons included
def weighted_ranks(values, weights):
    """Weighted mid-ranks of a 1-d array: for each value the weight of all smaller values plus half the weight of its ties."""
    _, inverse = np.unique(values, return_inverse=True)
    tie_weight = np.bincount(inverse, weights=weights)
    return (np.cumsum(tie_weight) - tie_weight + 0.5 * tie_weight)[inverse]


class CloneStructure:
    """Clone sizes, weights, within-clone cell pairs and variance constants for one set of cells.

    clone: one clone label per cell (any hashable; every cell counts, singletons included).
    Attributes: w (cell weights 1/n_c), N1 (clones), Nt (clones with n_c >= 2), ia/ib/wp (the within-clone cell pairs and their weights),
    A_rho, B_rho, a0, a1, a2, sigma_D (the constants of the variances, see the module header).
    """

    def __init__(self, clone):
        clone = np.asarray(clone)
        labels, inverse = np.unique(clone, return_inverse=True)
        size = np.bincount(inverse).astype(float)
        self.n_cells = len(clone)
        self.w = 1.0 / size[inverse]
        self.N1 = len(labels)
        twin = size >= 2
        self.Nt = int(twin.sum())
        if self.Nt == 0:
            raise ValueError("no clone has two or more cells")
        n_twin = size[twin]
        pairs_per_clone = n_twin * (n_twin - 1) / 2
        order = np.argsort(inverse, kind="stable")
        starts = np.concatenate([[0], np.cumsum(size.astype(int))[:-1]])
        ia, ib, wp = [], [], []
        for start, n in zip(starts[twin], size[twin].astype(int)):
            i, j = np.triu_indices(n, 1)
            ia.append(order[start + i]); ib.append(order[start + j]); wp.append(np.full(len(i), 1.0 / (n * (n - 1) / 2)))
        self.ia, self.ib, self.wp = np.concatenate(ia), np.concatenate(ib), np.concatenate(wp)
        # [2026-11-18] units of the sandwich variance: clone of every cell (all clones) and twin clone (0 .. Nt-1) of every within-clone pair
        self.clone_of_cell = inverse
        self.twin_clone_of_pair = np.repeat(np.arange(self.Nt), pairs_per_clone.astype(int))
        self.A_rho, self.B_rho = float((1.0 / size).sum()), float((1.0 - 1.0 / size).sum())
        self.a0 = float((1 / (2 * pairs_per_clone)).sum())
        self.a1 = float(((n_twin - 2) / (2 * pairs_per_clone)).sum())
        self.a2 = float(((n_twin ** 2 - 3 * n_twin + 3) / (2 * pairs_per_clone)).sum())
        self.sigma_D = np.sqrt((1.0 / (n_twin - 1)).sum()) / self.Nt
        # [2026-11-22] exact within-clone SD of rho_Delta and its shuffle p: size and cells of every twin clone (same order as twin_clone_of_pair)
        self.twin_sizes = n_twin
        self.twin_members = [order[start:start + n] for start, n in zip(starts[twin], size[twin].astype(int))]
        self._shuffle_bank = None                                    # shared batch of within-clone permutations, built on first use


def drop_singletons(clone):
    """[2026-11-22] Boolean mask of the cells whose clone has two or more cells (twins-only statistics, include_singletons=False)."""
    clone = np.asarray(clone)
    _, inverse, counts = np.unique(clone, return_inverse=True, return_counts=True)
    return counts[inverse] >= 2


def _draw_permutations(rng, sizes_by_group, n_draws):
    """[2026-11-22] Within-clone permutations for n_draws shuffles, in bulk: {"signs": (n_draws, k2) +-1 int8 for the clones of 2 cells,
    n: (n_draws, k_n, n) int16 permutation indices for the k_n clones of n > 2 cells} (argsort of a random matrix, one call per clone size)."""
    out = {}
    for n, k in sizes_by_group.items():
        if k == 0:
            continue
        if n == 2:
            out["signs"] = rng.choice(np.array([-1, 1], np.int8), size=(n_draws, k))
        else:
            out[n] = rng.random((n_draws, k, n), dtype=np.float32).argsort(axis=2).astype(np.int16)
    return out


def _null_sums(perms, twin_terms, groups):
    """[2026-11-22] Null values of sum_c 2/(n_c - 1) x~_c . y~_perm(c) for a batch of permutations.
    twin_terms: (positions among the 2-cell clones, 4 x~_1 y~_1); groups: {n: (positions among the n-cell clones, x~ (k, n), y~ (k, n))}."""
    pos2, t2 = twin_terms
    n_draws = next(iter(perms.values())).shape[0]
    null = np.zeros(n_draws)
    if len(pos2):
        null += perms["signs"][:, pos2].astype(np.float64) @ t2
    for n, (pos, xt, yt) in groups.items():
        if len(pos):
            yp = np.take_along_axis(np.broadcast_to(yt, (n_draws,) + yt.shape), perms[n][:, pos, :].astype(np.intp), axis=2)
            null += 2.0 / (n - 1) * np.einsum("bkn,kn->b", yp, xt)
    return null


def exact_shuffle_p_rho_Delta(structure, rx, ry, seed=0, key=(0, 0), max_shuffles=SHUFFLE_MAX):
    """[2026-11-22] Exact within-clone permutation p-value of rho_Delta for one gene pair (two-sided), adaptive number of shuffles.

    Null: inside every clone the y values are permuted among its cells (x fixed); ranks are fixed under this shuffle, so each shuffle is a
    Pearson-type sum on fixed centred ranks: T* = sum_c 2/(n_c - 1) x~_c . y~_perm(c) (2-cell clones: a random sign). Only clones where both
    genes vary contribute. p = (1 + #{|T*| >= |T_obs|}) / (B + 1).
    Shuffles: the first SHUFFLE_START are a batch shared by every pair of the clone structure (generated once, in bulk); while fewer than
    SHUFFLE_MIN_EVENTS null values reach |T_obs|, fresh batches of SHUFFLE_CHUNK are added (seeded by `seed` and the pair `key`) up to
    max_shuffles (default SHUFFLE_MAX = 1e5: p >= 1 / (1e5 + 1); a pair with no extreme null value at the cap gets that bound, which is
    conservative), so time is spent only on pairs whose p is still at the floor. Pairs share the first batch, so their p-values are slightly
    dependent (each p is valid).
    rx, ry: cell ranks of the two genes (one value per cell of the structure). Returns (p, number of shuffles B); (nan, 0) if no clone has
    both genes varying.
    """
    s = structure
    if s._shuffle_bank is None:                                      # shared first batch for every pair: permutations of ALL twin clones
        sizes = pd.Series(s.twin_sizes.astype(int))
        s._shuffle_index = {n: np.flatnonzero(sizes.values == n) for n in np.unique(sizes.values)}
        s._shuffle_bank = _draw_permutations(np.random.default_rng([seed, 2026, 11, 22]),
                                             {n: len(ix) for n, ix in s._shuffle_index.items()}, SHUFFLE_START)
    rank_in_group = {n: pd.Series(np.arange(len(ix)), index=ix) for n, ix in s._shuffle_index.items()}
    obs, pos2, t2, groups = 0.0, [], [], {}
    for c, (members, n) in enumerate(zip(s.twin_members, s.twin_sizes.astype(int))):
        xt = rx[members] - rx[members].mean(); yt = ry[members] - ry[members].mean()
        if (xt @ xt) == 0 or (yt @ yt) == 0:
            continue
        obs += 2.0 / (n - 1) * (xt @ yt)
        if n == 2:
            pos2.append(rank_in_group[2][c]); t2.append(4.0 * xt[0] * yt[0])
        else:
            g = groups.setdefault(n, ([], [], [])); g[0].append(rank_in_group[n][c]); g[1].append(xt); g[2].append(yt)
    if not pos2 and not groups:
        return np.nan, 0
    twin_terms = (np.array(pos2, int), np.array(t2))
    groups = {n: (np.array(p_, int), np.array(x_), np.array(y_)) for n, (p_, x_, y_) in groups.items()}
    bound = abs(obs) * (1 - 1e-12)
    events = int((np.abs(_null_sums(s._shuffle_bank, twin_terms, groups)) >= bound).sum()); n_shuffles = SHUFFLE_START
    if events < SHUFFLE_MIN_EVENTS and n_shuffles < max_shuffles:    # escalation: fresh draws for the contributing clones only
        rng = np.random.default_rng([seed, int(key[0]), int(key[1]), 1])
        sub2 = (np.arange(len(twin_terms[0])), twin_terms[1])
        subg = {n: (np.arange(len(p_)), x_, y_) for n, (p_, x_, y_) in groups.items()}
        sizes = {2: len(sub2[0])} | {n: len(p_) for n, (p_, _, _) in subg.items()}
        while events < SHUFFLE_MIN_EVENTS and n_shuffles < max_shuffles:
            perms = _draw_permutations(rng, sizes, SHUFFLE_CHUNK)
            events += int((np.abs(_null_sums(perms, sub2, subg)) >= bound).sum()); n_shuffles += SHUFFLE_CHUNK
    return (1 + events) / (n_shuffles + 1), n_shuffles


def _gene_block(structure, values):
    """Ranks and per-gene terms (cells x genes input): centred twin ranks, M, h (floored at 0), centred cell ranks and their weighted variance."""
    s = structure
    R = np.stack([weighted_ranks(values[:, j], s.w) for j in range(values.shape[1])], 1)
    mu = (s.wp[:, None] * 0.5 * (R[s.ia] + R[s.ib])).sum(0) / s.Nt
    ra, rb = R[s.ia] - mu, R[s.ib] - mu
    M = (s.wp[:, None] * 0.5 * (ra ** 2 + rb ** 2)).sum(0)
    h = np.maximum(0.0, (s.wp[:, None] * ra * rb).sum(0) / M)
    Rc = R - (s.w[:, None] * R).sum(0) / s.w.sum()
    # return dict(ra=ra, rb=rb, M=M, h=h, Rc=Rc, v=(s.w[:, None] * Rc ** 2).sum(0), d=ra - rb, dd=(s.wp[:, None] * (ra - rb) ** 2).sum(0))   # [2026-11-19 replaced: + frac]
    # return dict(ra=ra, rb=rb, M=M, h=h, Rc=Rc, v=(s.w[:, None] * Rc ** 2).sum(0), d=ra - rb, dd=(s.wp[:, None] * (ra - rb) ** 2).sum(0),
    #             frac=expressed_fraction(values))                    # [2026-11-19] fraction of cells > 0 (low-expression fallback of the sandwich)   # [2026-11-22 replaced: + R, Cd]
    d = ra - rb
    Gp = sparse.csr_matrix((np.ones(len(s.wp)), (s.twin_clone_of_pair, np.arange(len(s.wp)))), shape=(s.Nt, len(s.wp)))
    return dict(ra=ra, rb=rb, M=M, h=h, Rc=Rc, v=(s.w[:, None] * Rc ** 2).sum(0), d=d, dd=(s.wp[:, None] * d ** 2).sum(0),
                # frac=expressed_fraction(values),                  # [2026-11-19] fraction of cells > 0 (low-expression fallback of the sandwich)      [2026-12-03 removed with the sandwich]
                R=R,                                                # [2026-11-22] cell ranks (shuffle p of rho_Delta)
                Cd=np.asarray(Gp @ d ** 2))                         # [2026-11-22] per twin clone: sum of squared within-clone rank differences = n_c SS_c


# def _sandwich_sds(s, bx, by, rho, C, rho_Delta):      [2026-12-03 removed: sandwich variance]
    # """[2026-11-18] Sandwich SDs (nx, ny) of rho (unit = clone), rho_s and rho_Delta (unit = twin clone) of every pair of two gene blocks.
    # For each statistic r = sum(weight * x * y) / (number of units) of standardised values, u_unit = sum over the unit of weight * (x y - r (x^2 + y^2) / 2),
    # Var(r) = var(u) / (number of units)."""
    # G = sparse.csr_matrix((np.ones(s.n_cells), (s.clone_of_cell, np.arange(s.n_cells))), shape=(s.N1, s.n_cells))
    # Gp = sparse.csr_matrix((np.ones(len(s.wp)), (s.twin_clone_of_pair, np.arange(len(s.wp)))), shape=(s.Nt, len(s.wp)))
    # w, wp = s.w[:, None], s.wp[:, None]
    # xc, yc = bx["Rc"] / np.sqrt(bx["v"] / s.N1), by["Rc"] / np.sqrt(by["v"] / s.N1)
    # xa, xb = bx["ra"] / np.sqrt(bx["M"] / s.Nt), bx["rb"] / np.sqrt(bx["M"] / s.Nt)
    # ya, yb = by["ra"] / np.sqrt(by["M"] / s.Nt), by["rb"] / np.sqrt(by["M"] / s.Nt)
    # px, py = bx["d"] / np.sqrt(bx["dd"] / s.Nt), by["d"] / np.sqrt(by["dd"] / s.Nt)
    # sq_c_y = G @ (w * yc ** 2)
    # sq_t_y = Gp @ (wp * 0.5 * (ya ** 2 + yb ** 2))
    # sq_d_y = Gp @ (wp * py ** 2)
    # # out = {k: np.empty(rho.shape) for k in ("sigma_rho", "sigma_C", "sigma_D")}   # [2026-11-18 renamed: C -> rho_s]
    # out = {k: np.empty(rho.shape) for k in ("sigma_rho", "sigma_rho_s", "sigma_D")}
    # for i in range(xc.shape[1]):
        # u = G @ (w * xc[:, [i]] * yc) - rho[i] * ((G @ (w[:, 0] * xc[:, i] ** 2))[:, None] + sq_c_y) / 2
        # out["sigma_rho"][i] = np.sqrt(u.var(axis=0, ddof=1) / s.N1)
        # u = Gp @ (wp * 0.5 * (xa[:, [i]] * yb + xb[:, [i]] * ya)) - C[i] * ((Gp @ (wp[:, 0] * 0.5 * (xa[:, i] ** 2 + xb[:, i] ** 2)))[:, None] + sq_t_y) / 2
        # # out["sigma_C"][i] = np.sqrt(u.var(axis=0, ddof=1) / s.Nt)   # [2026-11-18 renamed: C -> rho_s]
        # out["sigma_rho_s"][i] = np.sqrt(u.var(axis=0, ddof=1) / s.Nt)
        # u = Gp @ (wp * px[:, [i]] * py) - rho_Delta[i] * ((Gp @ (wp[:, 0] * px[:, i] ** 2))[:, None] + sq_d_y) / 2
        # out["sigma_D"][i] = np.sqrt(u.var(axis=0, ddof=1) / s.Nt)
    # return out


# def _pair_matrices(s, bx, by):   # [2026-11-18 replaced: variance option]
def _pair_matrices(s, bx, by, variance="package"):
    """Statistics of every pair between two gene blocks (see _gene_block); dict of (nx, ny) arrays."""
    wp, w = s.wp[:, None], s.w[:, None]
    rho = ((bx["Rc"] * w).T @ by["Rc"]) / np.sqrt(np.outer(bx["v"], by["v"]))
    norm = np.sqrt(np.outer(bx["M"], by["M"]))
    S = 0.5 * ((bx["ra"] * wp).T @ by["ra"] + (bx["rb"] * wp).T @ by["rb"]) / norm
    C = 0.5 * ((bx["ra"] * wp).T @ by["rb"] + (bx["rb"] * wp).T @ by["ra"]) / norm
    rho_Delta = ((bx["d"] * wp).T @ by["d"]) / np.sqrt(np.outer(bx["dd"], by["dd"]))
    hx, hy = bx["h"][:, None], by["h"][None, :]
    sigma_rho = np.sqrt(s.A_rho + s.B_rho * hx * hy) / s.N1
    sigma_C = np.sqrt((1 + S ** 2) * s.a0 + (hx + hy) * s.a1 + hx * hy * s.a2) / s.Nt
    # return dict(rho=rho, S=S, C=C, U=S - C, rho_Delta=rho_Delta, h_x=np.broadcast_to(hx, S.shape), h_y=np.broadcast_to(hy, S.shape),
    #             sigma_rho=sigma_rho, sigma_C=sigma_C, sigma_D=np.full(S.shape, s.sigma_D),
    #             z_rho=rho / sigma_rho, z_rho_s=np.sign(S) * C / sigma_C, z_rho_Delta=rho_Delta / s.sigma_D)   # [2026-11-18 replaced: variance option]
    sigma_D = np.full(S.shape, s.sigma_D)
    # if variance == "sandwich":      [2026-12-03 removed: sandwich variance]
        # with np.errstate(all="ignore"):
            # sd = _sandwich_sds(s, bx, by, rho, C, rho_Delta)
        # # sigma_rho, sigma_C, sigma_D = sd["sigma_rho"], sd["sigma_C"], sd["sigma_D"]   # [2026-11-18 renamed: C -> rho_s]
        # # sigma_rho, sigma_C, sigma_D = sd["sigma_rho"], sd["sigma_rho_s"], sd["sigma_D"]   # [2026-11-19 replaced: package SD for low-expressed genes]
        # low = (bx["frac"] < MIN_EXPRESSED_FRACTION)[:, None] | (by["frac"] < MIN_EXPRESSED_FRACTION)[None, :]
        # sigma_rho, sigma_C, sigma_D = (np.where(low, package_sd, sd[key]) for package_sd, key in
                                       # ((sigma_rho, "sigma_rho"), (sigma_C, "sigma_rho_s"), (sigma_D, "sigma_D")))
    extra = {}
    if variance == "exact":                                          # [2026-11-22] exact within-clone permutation SD of rho_Delta + n_eff
        a = 4.0 / (s.twin_sizes ** 2 * (s.twin_sizes - 1) ** 3)       # v_c = 4 SS_x SS_y / (n_c - 1)^3 with SS = Cd / n_c
        sum_v = (bx["Cd"] * a[:, None]).T @ by["Cd"]
        sum_v2 = (bx["Cd"] ** 2 * a[:, None] ** 2).T @ by["Cd"] ** 2
        with np.errstate(all="ignore"):
            sigma_D = np.sqrt(sum_v / np.outer(bx["dd"], by["dd"]))
            extra["n_eff"] = sum_v ** 2 / sum_v2
    # return dict(rho=rho, S=S, C=C, U=S - C, rho_Delta=rho_Delta, h_x=np.broadcast_to(hx, S.shape), h_y=np.broadcast_to(hy, S.shape),   # [2026-11-18 renamed: C -> rho_s]
    # return dict(rho=rho, S=S, rho_s=C, U=S - C, rho_Delta=rho_Delta, h_x=np.broadcast_to(hx, S.shape), h_y=np.broadcast_to(hy, S.shape),   # [2026-11-22 replaced: + n_eff (exact)]
    return dict(rho=rho, S=S, rho_s=C, U=S - C, rho_Delta=rho_Delta, h_x=np.broadcast_to(hx, S.shape), h_y=np.broadcast_to(hy, S.shape),
                # sigma_rho=sigma_rho, sigma_C=sigma_C, sigma_D=sigma_D,   # [2026-11-18 renamed: C -> rho_s]
                sigma_rho=sigma_rho, sigma_rho_s=sigma_C, sigma_D=sigma_D,
                z_rho=rho / sigma_rho, z_rho_s=np.sign(S) * C / sigma_C, z_rho_Delta=rho_Delta / sigma_D, **extra)


# def clone_twin_stats_matrix(X, Y, clone, chunk_x=None, chunk_y=None, keys=None):   # [2026-11-18 replaced: variance option]
# def clone_twin_stats_matrix(X, Y, clone, chunk_x=None, chunk_y=None, keys=None, variance="package"):   # [2026-11-22 replaced: exact default, include_singletons]
def clone_twin_stats_matrix(X, Y, clone, chunk_x=None, chunk_y=None, keys=None, variance=DEFAULT_VARIANCE, include_singletons=False, shuffle_seed=0,
                            max_shuffles=SHUFFLE_MAX):
    """Statistics of every pair (column of X, column of Y) for cells with clone labels.

    Parameters
    ----------
    X, Y, clone : array, array, array
        X: cells x nx array, Y: cells x ny array (values used as given, e.g. CP10k), clone: one label per cell.
    chunk_x, chunk_y : int, optional
        Process the pairs in blocks of that many regulator / target columns (needed when nx * ny is large: the cost in
        memory is about (number of within-clone cell pairs) x chunk columns); None = everything at once.
    keys : list of str, optional
        Which statistics to return (default all).
    variance : {"exact", "package"}
        Standard deviations of the z-scores (see "Variance" in the module header). [2026-11-22] "exact" (default): package SDs for rho and
        rho_s, the exact within-clone permutation SD for rho_Delta, plus n_eff and the p-value of z_rho_Delta (p_rho_Delta: normal if
        n_eff >= N_EFF_MIN, else exact shuffle p; B_rho_Delta = number of shuffles, 0 for the normal p). "package": the package formulas
        throughout (before 2026-11-22 the default). [2026-12-03] "sandwich" (data-based SDs) removed.
    include_singletons : bool
        [2026-11-22] False (default): only cells of clones with >= 2 cells are used (ranks among them), so rho, S, rho_s and rho_Delta describe
        the same cells and rho = rho_s + rho_Delta sqrt((1 - h_x)(1 - h_y)) exactly (h unfloored). True: every cell (singletons too) enters
        the ranks and rho (Stage I) as before 2026-11-22.
    shuffle_seed : int
        [2026-11-22] Seed of the within-clone shuffles (exact variance, pairs with n_eff < N_EFF_MIN).
    max_shuffles : int
        [2026-11-22] Cap of the adaptive number of shuffles (default SHUFFLE_MAX = 1e5, p floor ~1e-5); raise it for smaller p-values.

    Returns
    -------
    dict
        (nx, ny) arrays: rho, S, rho_s, U, rho_Delta, h_x, h_y, sigma_rho, sigma_rho_s, sigma_D, z_rho, z_rho_s, z_rho_Delta;
        with variance="exact" also n_eff, p_rho_Delta, B_rho_Delta.
    """
    _check_variance(variance)
    X, Y, clone = np.asarray(X, float), np.asarray(Y, float), np.asarray(clone)
    if not include_singletons:                                       # [2026-11-22] twins only
        keep = drop_singletons(clone)
        X, Y, clone = X[keep], Y[keep], clone[keep]
    s = CloneStructure(clone)
    step_x, step_y = chunk_x or X.shape[1], chunk_y or Y.shape[1]
    out = {}
    for a in range(0, X.shape[1], step_x):
        bx = _gene_block(s, X[:, a:a + step_x])
        for b in range(0, Y.shape[1], step_y):
            # res = _pair_matrices(s, bx, _gene_block(s, Y[:, b:b + step_y]))   # [2026-11-18 replaced: variance option]
            by = _gene_block(s, Y[:, b:b + step_y])
            res = _pair_matrices(s, bx, by, variance)
            if variance == "exact":                                  # [2026-11-22] p-value of z_rho_Delta: normal, or shuffle when n_eff is small
                with np.errstate(all="ignore"):
                    p = 2 * norm.sf(np.abs(res["z_rho_Delta"]))
                n_shuffles = np.zeros(p.shape)
                for i, j in zip(*np.nonzero(np.isfinite(res["n_eff"]) & (res["n_eff"] < N_EFF_MIN))):
                    p[i, j], n_shuffles[i, j] = exact_shuffle_p_rho_Delta(s, bx["R"][:, i], by["R"][:, j], shuffle_seed, (a + i, b + j), max_shuffles)
                res["p_rho_Delta"], res["B_rho_Delta"] = p, n_shuffles
            for key in (keys or res):
                out.setdefault(key, np.empty((X.shape[1], Y.shape[1])))[a:a + step_x, b:b + step_y] = res[key]
    return out


# def clone_twin_stats(x, y, clone):   # [2026-11-18 replaced: variance option]
# def clone_twin_stats(x, y, clone, variance="package"):   # [2026-11-22 replaced: exact default, include_singletons]
def clone_twin_stats(x, y, clone, variance=DEFAULT_VARIANCE, include_singletons=False, shuffle_seed=0, max_shuffles=SHUFFLE_MAX):
    """Statistics of one gene pair: x, y one value per cell, clone one label per cell. Returns a dict of floats (see clone_twin_stats_matrix)."""
    # out = clone_twin_stats_matrix(np.asarray(x, float)[:, None], np.asarray(y, float)[:, None], clone)
    # out = clone_twin_stats_matrix(np.asarray(x, float)[:, None], np.asarray(y, float)[:, None], clone, variance=variance)   # [2026-11-22 replaced]
    out = clone_twin_stats_matrix(np.asarray(x, float)[:, None], np.asarray(y, float)[:, None], clone, variance=variance,
                                  include_singletons=include_singletons, shuffle_seed=shuffle_seed, max_shuffles=max_shuffles)
    return {key: float(np.asarray(value).ravel()[0]) for key, value in out.items()}


# [2026-10-23 replaced: correction (BH on z_rho) added]
# def _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds):
# def _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction="bh", fdr=0.05):   # [2026-11-18 replaced: variance]
# def _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction="bh", fdr=0.05, variance="package"):   # [2026-11-22 replaced]
def _infer_clones(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction="bh", fdr=0.05,
                  variance=DEFAULT_VARIANCE, include_singletons=False, max_shuffles=SHUFFLE_MAX):
    """Real-data scenario: clone-size aware statistics for all gene pairs (or regulators x targets) at one time point."""
    if time_points is not None and len(time_points) > 1:
        raise NotImplementedError("several time points are not implemented for the clones scenario (cross-time direction needs the real-data spec)")
    cells = table
    if time_points is not None:
        cells = table[table["time_step"] == time_points[0]]
    if not include_singletons:                                       # [2026-11-22] twins only (also for N_clones below)
        cells = cells[drop_singletons(cells["clone_id"].to_numpy())]
    clone = cells["clone_id"].to_numpy()
    if regulators is None:
        regulators, targets = list(genes), list(genes)
        pairs_wanted = "upper"
    else:
        targets = list(targets if targets is not None else genes)
        pairs_wanted = "all"
    # result = clone_twin_stats_matrix(cells[list(regulators)].to_numpy(float), cells[list(targets)].to_numpy(float), clone, chunk_x=chunk_x, chunk_y=chunk_y)   # [2026-11-18 replaced: variance]
    # result = clone_twin_stats_matrix(cells[list(regulators)].to_numpy(float), cells[list(targets)].to_numpy(float), clone, chunk_x=chunk_x, chunk_y=chunk_y, variance=variance)   # [2026-11-22 replaced]
    result = clone_twin_stats_matrix(cells[list(regulators)].to_numpy(float), cells[list(targets)].to_numpy(float), clone, chunk_x=chunk_x, chunk_y=chunk_y,
                                     variance=variance, include_singletons=True, max_shuffles=max_shuffles)   # singletons already removed above if include_singletons=False
    n_clones, n_twin = CloneStructure(clone).N1, CloneStructure(clone).Nt
    rows_i, cols_j = np.triu_indices(len(regulators), 1) if pairs_wanted == "upper" else np.indices((len(regulators), len(targets))).reshape(2, -1)
    keep = np.asarray(regulators)[rows_i] != np.asarray(targets)[cols_j]            # a regulator that is also a target is not paired with itself
    rows_i, cols_j = rows_i[keep], cols_j[keep]
    frame = pd.DataFrame({"gene_x": np.asarray(regulators)[rows_i], "gene_y": np.asarray(targets)[cols_j]})
    frame["t_a"] = time_points[0] if time_points is not None else np.nan
    frame["N_clones"], frame["N_twin_clones"] = n_clones, n_twin
    for key, matrix in result.items():
        frame[key] = matrix[rows_i, cols_j]
    # [2026-10-23 replaced: correction (BH on z_rho) added]
    # frame["inference_scenario"] = classify_inference_scenario(frame.z_rho, frame.z_rho_s, frame.z_rho_delta, z_thresholds)
    p_Delta = frame["p_rho_Delta"] if "p_rho_Delta" in frame else None          # [2026-11-22] exact: p of z_rho_Delta (normal or shuffle)
    if correction == "bh":
        frame["q_rho"] = q_values_of_z_rho(frame.z_rho)
        # frame["q_rho_Delta"] = q_values_of_z_rho_Delta(frame.z_rho_Delta, frame.z_rho, fdr)   # [2026-11-22 replaced: + p_rho_Delta]
        frame["q_rho_Delta"] = q_values_of_z_rho_Delta(frame.z_rho_Delta, frame.z_rho, fdr, p_Delta)
    # frame["inference_scenario"] = classify_inference_scenario(frame.z_rho, frame.z_rho_s, frame.z_rho_Delta, z_thresholds, correction, fdr)   # [2026-11-22 replaced]
    frame["inference_scenario"] = classify_inference_scenario(frame.z_rho, frame.z_rho_s, frame.z_rho_Delta, z_thresholds, correction, fdr, p_Delta)
    return frame
