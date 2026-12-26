"""Score gene pairs from clones: co-expression, shared state, regulation and (with two time points) direction.

Cells of one clone share their history. If two genes vary together between clones, the cells inherited a common state. If they also
vary together between the cells of one clone, the genes are likely linked by regulation. TwINFER splits the correlation of two genes
into these two parts and gives each a z-score.

Example
    from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
    result = infer_with_twinfer(table, genes, time_points=[20])                     # simulated twin pairs, one time point
    result = infer_with_twinfer(cells, genes, time_points=[1, 20])                  # two time points: adds the direction
    result = infer_with_twinfer(cells, genes, regulators=tfs, targets=genes)        # real data: one row per cell, with its clone_id
With two time points every cell is measured at one of them. A simulation follows the same cells over time, so choose the measured cells first
with `twinfer.simulation.sample_cells.sample_cells_once`.

What the scores mean (column name, symbol in the paper)
    rho        rho-hat         Spearman correlation of the two genes in the same cell, over the cells of clones with at least two cells
                               (include_singletons=True: over all cells, which is rho without a hat in the paper)
    rho_s      rho-hat_s       twin-shared part: gene X in one cell with gene Y in another cell of the same clone
    rho_Delta  rho-hat_Delta   twin-difference part: correlation of the differences between cells of the same clone
    rho_dag    rho-hat_dagger  cross-time part: gene X in a cell at the first time with gene Y in a cell of the same clone at the second time
    h_x, h_y   h-hat           how similar cells of one clone are in that gene (0 = not at all, 1 = identical); a negative value is reported as 0
    z_...                      the correlation divided by its standard deviation when there is no such effect

For twin pairs, rho = rho_s + rho_Delta sqrt((1 - h_x)(1 - h_y)) holds exactly for the measured h-hat. A negative h-hat is reported as 0, so for
those pairs the columns do not add up exactly; the correlations and z-scores are not affected.

Which cells are used at two time points
    rho, rho_s, rho_Delta at a time    clones with at least two cells at that time
    rho_dag                            clones with at least one cell at each time

Input is checked, never repaired: missing expression values and cells without a clone raise an error.

The three files of the inference
    covariance_decomposition_z_scores    this file: `infer_with_twinfer`, input checks, significance and inference scenarios
    analytical_z_scores                  every correlation, standard deviation and z-score that comes from a formula
    numerical_z_scores                   everything found by shuffling, leaving out clones (jackknife) or drawing again (bootstrap)
"""
import json
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

# Some of these names are not used below; scripts import them from here.
from twinfer.inference.analytical_z_scores import (
    DEFAULT_VARIANCE, N_EFF_MIN, CloneStructure, _check_clone_ids, _check_variance, _clone_mean_ranks, _gene_block, _pair_matrices,
    average_rank, clone_twin_stats, clone_twin_stats_matrix, cross_time_correlation, drop_singletons, twin_stats, weighted_ranks)
from twinfer.inference.numerical_z_scores import (
    SHUFFLE_MAX, bootstrap_null_rho_s, cross_jackknife_any_size, exact_shuffle_p_rho_Delta, shuffle_cross_time_null, shuffle_direction, shuffle_nulls)

# Values of `setting` in infer_with_twinfer
SETTINGS = ("single_time_point", "two_time_points")
# Values of `method` in infer_with_twinfer
METHODS = ("analytical", "numerical")
# The four inference scenarios of the paper
INFERENCE_SCENARIOS = {1: "no regulation", 2: "regulation", 3: "regulation + heterogeneity", 4: "heterogeneity"}

# --------------------------------------------------------------------------------------------------
# Main function
# --------------------------------------------------------------------------------------------------
def infer_with_twinfer(table, genes, time_points=None, setting="auto", seed=0,
                       regulators=None, targets=None, chunk_x=100, chunk_y=300, z_thresholds=(1.96, 1.96, 1.96), n_permutations=1000,
                       correction="bh", fdr=0.05, cross_correlation_pairs="all", save_to=None, variance=DEFAULT_VARIANCE,
                       include_singletons=False, max_shuffles=SHUFFLE_MAX, method="analytical", n_draws=1000):
    """Score every gene pair for co-expression, shared state and regulation, and for direction if there are two time points.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per cell: clone_id, one column per gene (real data already normalised) and, if there are several time points, time_step.
        Clones can have any size; a twin pair is a clone of two cells. With two time points every cell may appear only once: for a
        simulation, use `sample_cells_once` first.
    genes : list of str
        Gene columns to score. Every pair is scored once.
    time_points : list, optional
        The time point to use, e.g. [20], or two of them, e.g. [1, 20]. Can be left out if the table has only one.
    setting : {"auto", "single_time_point", "two_time_points"}
        "single_time_point"  the three z-scores and the inference scenario at one time point
        "two_time_points"    the same at both time points, and the direction
        "auto" (default) chooses by the number of time points.
    seed : int
        Makes the shuffles repeatable.
    regulators, targets : list of str, optional
        One time point only: score each regulator against each target instead of all pairs of genes. Without targets, each regulator is
        scored against all genes. A pair of two genes that are in both lists is scored once, because these scores have no direction.
    chunk_x, chunk_y : int
        One time point only: number of genes handled at once. Smaller values need less memory.
    z_thresholds : tuple of float
        With correction="none", a z-score is significant when its size is above these values (z_rho, z_rho_s, z_rho_Delta).
    n_permutations : int
        Two time points: number of shuffles for p_delta.
    correction : {"bh", "none"}
        "bh" (default) corrects for testing many pairs (Benjamini-Hochberg), "none" does not.
    fdr : float
        With correction="bh", a q-value up to this is significant.
    cross_correlation_pairs : {"all", "significant_rho", "regulation"}
        Two time points: the pairs whose direction is tested. "significant_rho": pairs co-expressed at the second time. "regulation": pairs
        in scenario 2 or 3 at the second time.
    save_to : str, optional
        Save the result here (.csv, .csv.gz, .tsv, .tsv.gz or .parquet), with the settings of the call next to it.
    variance : {"exact", "normal_approximation"}
        How the standard deviation of rho_Delta is computed (formulas at the top of `analytical_z_scores`).
    include_singletons : bool
        False (default): only cells with another cell of their clone at that time point are used. True: cells without one also count
        for rho and the ranks. The cross-time correlations always use every clone with cells at both times.
    max_shuffles : int
        Largest number of shuffles for the p-value of rho_Delta when few clones contribute.
    method : {"analytical", "numerical"}
        Where the standard deviations of z_rho, z_rho_s, z_rho_Delta and z_dag come from. "analytical" (default): from formulas, fast.
        "numerical": from shuffles and a bootstrap of the data (top of `numerical_z_scores`), slow; use it to check a few gene pairs. It
        needs include_singletons=False and variance="exact", and its z_rho_s is unreliable for genes detected in few cells. The other scores are always found numerically.
    n_draws : int
        method="numerical": number of shuffles and of bootstrap draws. With 1000, a z-score is known to about 2 %.

    Returns
    -------
    pandas.DataFrame
        One row per gene pair (gene_x, gene_y, t_a, and t_b with two time points) and the columns below. N_clones: clones used; N_twin_clones: those with at
        least two cells. Two time points: N_a and N_b clones with at least two cells at the first and at the second time, N_cross clones with cells at both.

        rho, rho_s, rho_Delta        the correlations explained at the top of this file
        z_rho                        large: the genes are co-expressed
        z_rho_s                      large: the genes vary together between clones (shared state)
        z_rho_Delta                  large: the genes vary together within clones (regulation)
        q_rho, q_rho_s, q_rho_Delta  their p-values corrected for many pairs (correction="bh")
        inference_scenario           1 no regulation, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity

        With two time points these columns end in _ta (first time) and _tb (second time), and the direction is added (xy = gene_x to gene_y,
        yx = gene_y to gene_x):

        rho_dag_xy, rho_dag_yx       cross-time correlations
        z_dag_xy, z_dag_yx           their z-scores
        z_rho_dag_minus_rho_s_xy/_yx z-score of |rho_dag| - |rho_s|: large when the early gene predicts the late gene better than the shared
                                     state alone explains
        delta, p_delta               |rho_dag_xy| - |rho_dag_yx| and its shuffle p-value

        With method="numerical", rho_kept is the fraction of rho that the bootstrap for z_rho_s could keep (1 = all). z_rho_s is NaN, with a
        warning, if the bootstrap is not possible for a pair.

        A gene that never varies gives NaN.
    """
    # Save the result: run without saving, then write the table and the settings of this call.
    if save_to is not None:
        if not str(save_to).endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".parquet")):
            raise ValueError("save_to must end in .csv, .csv.gz, .tsv, .tsv.gz or .parquet")
        result = infer_with_twinfer(table, genes, time_points, setting, seed, regulators, targets, chunk_x, chunk_y, z_thresholds,
                                    n_permutations, correction, fdr, cross_correlation_pairs, variance=variance, include_singletons=include_singletons,
                                    max_shuffles=max_shuffles, method=method, n_draws=n_draws)
        settings = dict(genes=list(genes), time_points=None if time_points is None else list(time_points), setting=setting, seed=seed,
                        regulators=None if regulators is None else list(regulators),
                        targets=None if targets is None else list(targets), z_thresholds=list(z_thresholds), n_permutations=n_permutations,
                        correction=correction, fdr=fdr, cross_correlation_pairs=cross_correlation_pairs, variance=variance,
                        include_singletons=include_singletons, max_shuffles=max_shuffles, method=method, n_draws=n_draws, n_rows=len(result),
                        saved=datetime.now().isoformat(timespec="seconds"))
        save_result(result, save_to, settings)
        return result
    # Check the table and choose the setting.
    if not table.columns.is_unique:
        raise ValueError("the table has duplicate column names: " + ", ".join(sorted(set(table.columns[table.columns.duplicated()]))))
    if "clone_id" not in table.columns:
        raise ValueError("the table has no clone_id column")
    if time_points is not None:
        if np.isscalar(time_points):
            raise ValueError(f"time_points must be a list, e.g. time_points=[{time_points!r}]")
        time_points = list(time_points)
    if time_points is None and "time_step" in table.columns:
        found = sorted(table["time_step"].dropna().unique().tolist())
        if len(found) > 1:
            raise ValueError(f"the time points found in the table are {', '.join(map(str, found))}: specify which to use for the inference, "
                             f"e.g. time_points=[{found[0]!r}]")
    if setting not in ("auto",) + SETTINGS:
        raise ValueError(f'setting must be "auto" or one of {SETTINGS}')
    if setting == "auto":
        n = 1 if time_points is None else len(time_points)
        if n not in (1, 2):
            raise ValueError(f"time_points must have one or two time points, but {n} were given. Call infer_with_twinfer once per time "
                             "point, or once per pair of time points")
        setting = "single_time_point" if n == 1 else "two_time_points"
    if time_points is not None:
        _check_time_points(setting, time_points)
        if "time_step" not in table.columns:
            raise ValueError("time_points was given, but the table has no time_step column")
        absent = [t for t in time_points if not (table["time_step"] == t).any()]
        if absent:
            raise ValueError(f"time point {_listed(absent)} is not in the table; the table has {_listed(sorted(table['time_step'].dropna().unique().tolist()))}")
    if correction not in ("none", "bh"):
        raise ValueError('correction must be "none" or "bh"')
    _check_variance(variance)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "numerical":
        if include_singletons:
            raise ValueError('method="numerical" needs include_singletons=False')
        if variance != "exact":
            raise ValueError('variance chooses a formula, so it cannot be changed with method="numerical"')
        if not isinstance(n_draws, (int, np.integer)) or n_draws < 2:
            raise ValueError("n_draws must be a whole number of at least 2")
    # The analytical z-scores need no draws.
    n_draws = n_draws if method == "numerical" else None
    if cross_correlation_pairs not in ("all", "significant_rho", "regulation"):
        raise ValueError('cross_correlation_pairs must be "all", "significant_rho" or "regulation"')
    # Check the gene lists.
    for label, names in (("genes", genes), ("regulators", regulators), ("targets", targets)):
        if names is not None and len(set(names)) != len(list(names)):
            raise ValueError(f"duplicate names in {label}: " + ", ".join(sorted({n for n in names if list(names).count(n) > 1})))
        absent = [n for n in (names or []) if n not in table.columns]
        if absent:
            raise ValueError(f"{len(absent)} of the {label} are not columns of the table: {_listed(absent)}")
    if len(genes) < 2 and (setting == "two_time_points" or regulators is None):
        raise ValueError(f"at least two genes are needed to score a pair, but {len(genes)} was given")
    if setting == "two_time_points" and (regulators is not None or targets is not None):
        raise ValueError("regulators and targets are only available with one time point")
    if setting == "single_time_point":
        return _infer_one_time_point(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction, fdr, variance,
                                     include_singletons, max_shuffles, seed, n_draws)
    if time_points is None:
        raise ValueError(f'setting="{setting}" needs time_points')
    return _infer_two_time_points(table, genes, sorted(time_points), seed, z_thresholds, n_permutations, correction, fdr, cross_correlation_pairs,
                                  variance, include_singletons, max_shuffles, n_draws)


def _infer_one_time_point(table, genes, time_points, regulators, targets, chunk_x, chunk_y, z_thresholds, correction, fdr, variance,
                          include_singletons, max_shuffles, seed, n_draws):
    """Setting "single_time_point" of `infer_with_twinfer`: clones of any size at one time point."""
    if regulators is None and targets is not None:
        raise ValueError("targets needs regulators: give both lists to score regulators x targets, or neither to score all pairs of genes")
    cells = table
    if time_points is not None:
        cells = table[table["time_step"] == time_points[0]]
    _check_clone_ids(cells["clone_id"].to_numpy())
    _check_expression(cells, dict.fromkeys(list(regulators) + list(targets if targets is not None else genes) if regulators is not None else genes))
    # Keep only the cells with another cell of their clone at this time point.
    if not include_singletons:
        cells = cells[drop_singletons(cells["clone_id"].to_numpy())]
    clone = cells["clone_id"].to_numpy()
    if regulators is None:
        regulators, targets = list(genes), list(genes)
        pairs_wanted = "upper"
    else:
        targets = list(targets if targets is not None else genes)
        pairs_wanted = "all"
    result = clone_twin_stats_matrix(cells[list(regulators)].to_numpy(float), cells[list(targets)].to_numpy(float), clone, chunk_x=chunk_x, chunk_y=chunk_y,
                                     variance=variance, include_singletons=True, max_shuffles=max_shuffles, shuffle_seed=seed)
    structure = CloneStructure(clone)
    rows_i, cols_j = np.triu_indices(len(regulators), 1) if pairs_wanted == "upper" else np.indices((len(regulators), len(targets))).reshape(2, -1)
    # A regulator that is also a target is not paired with itself.
    keep = np.asarray(regulators)[rows_i] != np.asarray(targets)[cols_j]
    rows_i, cols_j = rows_i[keep], cols_j[keep]
    # Two genes that are in both lists would form two rows with the same scores: keep the first.
    if pairs_wanted == "all":
        place = pd.Index(regulators).get_indexer(targets)
        repeated = np.isin(regulators, targets)[rows_i] & (place[cols_j] >= 0) & (place[cols_j] < rows_i)
        rows_i, cols_j = rows_i[~repeated], cols_j[~repeated]
    frame = pd.DataFrame({"gene_x": np.asarray(regulators)[rows_i], "gene_y": np.asarray(targets)[cols_j]})
    frame["t_a"] = time_points[0] if time_points is not None else np.nan
    frame["N_clones"], frame["N_twin_clones"] = structure.N1, structure.Nt
    for key, matrix in result.items():
        frame[key] = matrix[rows_i, cols_j]
    if n_draws:
        _use_numerical_z_scores(frame, "", cells[list(regulators)].to_numpy(float), cells[list(targets)].to_numpy(float), clone, rows_i, cols_j,
                                n_draws, seed)
    _add_scenarios(frame, "", z_thresholds, correction, fdr)
    return frame


def _infer_two_time_points(table, genes, time_points, seed, z_thresholds, n_permutations, correction, fdr, cross_correlation_pairs, variance,
                           include_singletons, max_shuffles, n_draws):
    """Setting "two_time_points" of `infer_with_twinfer`: clones of any size, every cell measured at one of two time points."""
    genes = list(genes)
    table = table[table["time_step"].isin(time_points)]
    _check_clone_ids(table["clone_id"].to_numpy())
    _check_measured_once(table)
    _check_expression(table, genes)
    # The cells of each time point decide what a clone is used for: two or more cells at a time for the scores at that time, cells at both times
    # for the direction.
    early, late = (table[table["time_step"] == t] for t in time_points)
    clones_early, clones_late = (cells["clone_id"].to_numpy() for cells in (early, late))
    values_early, values_late = (cells[genes].to_numpy(float) for cells in (early, late))
    cross = pd.Index(pd.unique(clones_early))
    cross = cross[cross.isin(clones_late)]
    if len(cross) < 2:
        raise ValueError(f"the direction needs clones with cells at both time points, but {len(cross)} clone(s) have cells at {time_points[0]} and at "
                         f"{time_points[1]}. Check that the clone ids are the same at both time points, or score each time point on its own")
    # Step 1: score every pair at each of the two times.
    stats, n_twin, n_used = {}, {}, {}
    for suffix, time_step, clones, values in (("ta", time_points[0], clones_early, values_early), ("tb", time_points[1], clones_late, values_late)):
        has_sister = drop_singletons(clones)
        if not has_sister.any():
            raise ValueError(f"no clone has two or more cells at time point {time_step}")
        n_twin[suffix] = len(pd.unique(clones[has_sister]))
        used = np.ones(len(clones), bool) if include_singletons else has_sister
        n_used[suffix] = len(pd.unique(clones[used]))
        with np.errstate(all="ignore"):
            stats[suffix] = clone_twin_stats_matrix(values[used], values[used], clones[used], variance=variance, include_singletons=True, shuffle_seed=seed,
                                                    max_shuffles=max_shuffles)
        # A gene that never varies has no correlation.
        constant = np.ptp(values[used], axis=0) == 0
        for key in stats[suffix]:
            stats[suffix][key] = np.where(constant[:, None] | constant[None, :], np.nan, stats[suffix][key])
    first, second = np.triu_indices(len(genes), 1)
    frame = pd.DataFrame({"gene_x": [genes[i] for i in first], "gene_y": [genes[j] for j in second]})
    frame["t_a"], frame["t_b"] = time_points
    frame["N_a"], frame["N_b"], frame["N_cross"] = n_twin["ta"], n_twin["tb"], len(cross)
    frame["N_clones_ta"], frame["N_clones_tb"] = n_used["ta"], n_used["tb"]
    for suffix in ("ta", "tb"):
        frame = frame.assign(**{f"{name}_{suffix}": matrix[first, second] for name, matrix in stats[suffix].items()})
    if n_draws:
        for k, (suffix, clones, values) in enumerate((("_ta", clones_early, values_early), ("_tb", clones_late, values_late))):
            used = drop_singletons(clones)
            _use_numerical_z_scores(frame, suffix, values[used], values[used], clones[used], first, second, n_draws, [seed, k])
    stat_columns = list(frame.columns)
    # Step 2: scenario of every pair at each time.
    for suffix in ("_ta", "_tb"):
        _add_scenarios(frame, suffix, z_thresholds, correction, fdr)
    # Step 3: direction of the chosen pairs.
    if cross_correlation_pairs == "all":
        chosen = np.ones(len(frame), dtype=bool)
    elif cross_correlation_pairs == "significant_rho":
        chosen = (frame["q_rho_tb"] <= fdr).to_numpy() if correction == "bh" else (np.abs(frame["z_rho_tb"]) > z_thresholds[0]).to_numpy()
    else:
        chosen = frame["inference_scenario_tb"].isin([2, 3]).fillna(False).to_numpy(dtype=bool)
    cross_columns = ["rho_dag_xy", "rho_dag_yx", "z_dag_xy", "z_dag_yx", "delta", "p_delta"]
    if variance == "exact":
        cross_columns += ["sigma_dag_xy", "sigma_dag_yx", "sigma_dir_xy", "sigma_dir_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"]
    # Mean rank of every clone at each time: the mean product over all early-late pairs of a clone is the product of its two means.
    n_cross, clone_means, spreads = len(cross), [], []
    for clones, values in ((clones_early, values_early), (clones_late, values_late)):
        index = cross.get_indexer(clones)
        means, spread = _clone_mean_ranks(values[index >= 0], index[index >= 0], n_cross)
        clone_means.append(means); spreads.append(spread)
    (mean_a, mean_b), (spread_a, spread_b) = clone_means, spreads
    if n_draws:
        null_mean, null_sd = shuffle_cross_time_null(mean_a, mean_b, spread_a, spread_b, n_draws, seed)
    perm_rng = np.random.RandomState(seed + 1)
    directions = np.full((len(frame), len(cross_columns)), np.nan)
    for row in np.flatnonzero(chosen):
        x, y = first[row], second[row]
        xa, ya, xb, yb = mean_a[:, x], mean_a[:, y], mean_b[:, x], mean_b[:, y]
        # No direction for a gene that never varies. The random numbers are still drawn, so the other pairs do not change.
        if np.isnan(spread_a[[x, y]]).any() or np.isnan(spread_b[[x, y]]).any():
            for k in range(n_permutations):
                perm_rng.permutation(n_cross)
            continue
        rho_xy, sd_xy, z_xy, norm_xy = cross_time_correlation(xa, yb, spread_a[x], spread_b[y])
        rho_yx, sd_yx, z_yx, norm_yx = cross_time_correlation(ya, xb, spread_a[y], spread_b[x])
        if n_draws:
            sd_xy, sd_yx = null_sd[x, y], null_sd[y, x]
            z_xy, z_yx = (rho_xy - null_mean[x, y]) / sd_xy, (rho_yx - null_mean[y, x]) / sd_yx
        delta, p_delta = shuffle_direction(xa, ya, xb, yb, norm_xy, norm_yx, n_permutations, perm_rng)
        result = [rho_xy, rho_yx, z_xy, z_yx, delta, p_delta]
        if variance == "exact":
            test = cross_jackknife_any_size(values_early[:, [x, y]], clones_early, values_late[:, [x, y]], clones_late, include_singletons)
            result += [sd_xy, sd_yx] + [test[name] for name in cross_columns[-4:]]
        directions[row] = result
    after = [column for column in frame.columns if column not in stat_columns]
    return pd.concat([frame[stat_columns], pd.DataFrame(directions, columns=cross_columns), frame[after]], axis=1)


def _use_numerical_z_scores(frame, suffix, X, Y, clone, rows_i, cols_j, n_draws, seed):
    """Replace the analytical standard deviations and z-scores in `frame` by numerical ones, and add rho_kept (method="numerical").

    suffix: "" or, with two time points, "_ta" or "_tb". X, Y: cells x genes. rows_i, cols_j: gene of X and gene of Y in every row of `frame`.
    """
    structure = CloneStructure(clone)
    with np.errstate(all="ignore"):
        nulls = shuffle_nulls(structure, _gene_block(structure, X), _gene_block(structure, Y), n_draws, seed)
    for name, sigma in (("rho", "sigma_rho"), ("rho_Delta", "sigma_D")):
        mean, sd = (matrix[rows_i, cols_j] for matrix in nulls[name])
        frame[sigma + suffix] = sd
        frame["z_" + name + suffix] = (frame[name + suffix] - mean) / sd
    # With few contributing clones the p-value of rho_Delta already comes from shuffles.
    few = (frame["n_eff" + suffix] < N_EFF_MIN).to_numpy()
    frame["p_rho_Delta" + suffix] = np.where(few, frame["p_rho_Delta" + suffix], 2 * norm.sf(np.abs(frame["z_rho_Delta" + suffix])))
    # rho_s: one bootstrap per pair.
    bootstrap, reasons = np.full((len(frame), 3), np.nan), []
    for row, (i, j) in enumerate(zip(rows_i, cols_j)):
        # A gene that never varies has no correlation.
        if np.ptp(X[:, i]) == 0 or np.ptp(Y[:, j]) == 0:
            continue
        try:
            bootstrap[row] = bootstrap_null_rho_s(X[:, i], Y[:, j], clone, n_draws, np.append(seed, row))
        except ValueError as error:
            reasons.append(str(error))
    mean, sd, frame["rho_kept" + suffix] = bootstrap.T
    frame["sigma_rho_s" + suffix] = sd
    frame["z_rho_s" + suffix] = np.sign(frame["U" + suffix] + frame["rho_s" + suffix]) * (frame["rho_s" + suffix] - mean) / sd
    if reasons:
        warnings.warn(f"no numerical z_rho_s for {len(reasons)} of {len(frame)} gene pairs, for example: {reasons[0]}", RuntimeWarning,
                      stacklevel=4)


def _add_scenarios(frame, suffix, z_thresholds, correction, fdr):
    """Add the q-values (correction="bh") and the inference scenario of every pair. suffix: "" or, with two time points, "_ta" or "_tb"."""
    z_rho, z_rho_s, z_rho_Delta = (frame[name + suffix] for name in ("z_rho", "z_rho_s", "z_rho_Delta"))
    p_Delta = frame["p_rho_Delta" + suffix] if "p_rho_Delta" + suffix in frame else None
    if correction == "bh":
        frame["q_rho" + suffix] = q_values_of_z_rho(z_rho)
        frame["q_rho_s" + suffix] = q_values_of_z_rho_s(z_rho_s, z_rho, fdr)
        frame["q_rho_Delta" + suffix] = q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr, p_Delta)
    frame["inference_scenario" + suffix] = classify_inference_scenario(z_rho, z_rho_s, z_rho_Delta, z_thresholds, correction, fdr, p_Delta)


# --------------------------------------------------------------------------------------------------
# Significance and inference scenarios
# --------------------------------------------------------------------------------------------------
def benjamini_hochberg(p):
    """Adjust p-values for testing many pairs (Benjamini-Hochberg). Returns one q-value per p-value; NaN stays NaN.

    Calling every pair with q <= 0.05 significant means that about 5 % of those calls are expected to be false.
    """
    p = np.atleast_1d(np.asarray(p, float))
    q = np.full(len(p), np.nan)
    # Missing p-values are not counted as tests.
    defined = np.flatnonzero(~np.isnan(p))
    order = defined[np.argsort(p[defined])]
    ranked = len(order) * p[order] / np.arange(1, len(order) + 1)
    # A smaller p-value must not get a larger q-value.
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def q_values_of_z_rho(z_rho):
    """Adjusted p-values (q-values) of z_rho over all pairs."""
    return benjamini_hochberg(2 * norm.sf(np.abs(np.atleast_1d(np.asarray(z_rho, float)))))


def q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr=0.05, p_rho_Delta=None):
    """Adjusted p-values (q-values) of z_rho_Delta, corrected only over the pairs that are co-expressed (q-value of z_rho <= fdr).

    The other pairs get NaN. p_rho_Delta: p-values to use instead of those from the bell curve, e.g. from shuffles.
    """
    z_rho_Delta = np.atleast_1d(np.asarray(z_rho_Delta, float))
    # Only co-expressed pairs are tested further.
    passing = q_values_of_z_rho(z_rho) <= fdr
    q = np.full(len(z_rho_Delta), np.nan)
    p = 2 * norm.sf(np.abs(z_rho_Delta)) if p_rho_Delta is None else np.atleast_1d(np.asarray(p_rho_Delta, float))
    q[passing] = benjamini_hochberg(p[passing])
    return q


def q_values_of_z_rho_s(z_rho_s, z_rho, fdr=0.05):
    """Adjusted p-values (q-values) of z_rho_s, corrected only over the pairs that are co-expressed (q-value of z_rho <= fdr).

    The other pairs get NaN.
    """
    z_rho_s = np.atleast_1d(np.asarray(z_rho_s, float))
    # Only co-expressed pairs are tested further.
    passing = q_values_of_z_rho(z_rho) <= fdr
    q = np.full(len(z_rho_s), np.nan)
    q[passing] = benjamini_hochberg(2 * norm.sf(np.abs(z_rho_s[passing])))
    return q


def classify_inference_scenario(z_rho, z_rho_s, z_rho_Delta, thresholds=(1.96, 1.96, 1.96), correction="none", fdr=0.05, p_rho_Delta=None):
    """Assign each gene pair to one of the four inference scenarios.

        1  no regulation                       z_rho not significant
        2  regulation                    z_rho significant, z_rho_s not
        3  regulation + heterogeneity    z_rho, z_rho_s and z_rho_Delta significant
        4  heterogeneity                 z_rho and z_rho_s significant, z_rho_Delta not

    Parameters
    ----------
    z_rho, z_rho_s, z_rho_Delta : float or array
        The three z-scores of each pair.
    thresholds : tuple of float
        With correction="none", a z-score is significant when its size is above these values (z_rho, z_rho_s, z_rho_Delta).
    correction : {"none", "bh"}
        "none" tests each pair on its own. "bh" corrects for testing many pairs: z_rho over all pairs, then z_rho_s and z_rho_Delta over
        the pairs with a significant z_rho.
    fdr : float
        With correction="bh", a q-value up to this is significant.
    p_rho_Delta : float or array, optional
        p-values of z_rho_Delta to use instead of those from the bell curve.

    Returns
    -------
    array of 1-4, or <NA> where a z-score that is needed is missing.
    """
    z_rho, z_rho_s, z_rho_Delta = (np.atleast_1d(np.asarray(z, float)) for z in (z_rho, z_rho_s, z_rho_Delta))
    if correction not in ("none", "bh"):
        raise ValueError('correction must be "none" or "bh"')
    # Pairs that are not co-expressed have NaN q-values for the next two tests, which count as not significant.
    if correction == "bh":
        sig_rho = q_values_of_z_rho(z_rho) <= fdr
        sig_s = q_values_of_z_rho_s(z_rho_s, z_rho, fdr) <= fdr
        sig_delta = q_values_of_z_rho_Delta(z_rho_Delta, z_rho, fdr, p_rho_Delta) <= fdr
    else:
        sig_rho = np.abs(z_rho) > thresholds[0]
        sig_s = np.abs(z_rho_s) > thresholds[1]
        if p_rho_Delta is None:
            sig_delta = np.abs(z_rho_Delta) > thresholds[2]
        else:
            # The p-value that corresponds to the z threshold.
            sig_delta = np.atleast_1d(np.asarray(p_rho_Delta, float)) < 2 * norm.sf(thresholds[2])
    scenario = np.where(~sig_rho, 1, np.where(~sig_s, 2, np.where(sig_delta, 3, 4)))
    # A missing z-score only matters if the decision needs it.
    undefined = np.isnan(z_rho) | (sig_rho & np.isnan(z_rho_s)) | (sig_rho & sig_s & np.isnan(z_rho_Delta))
    result = pd.array(scenario, dtype="Int64")
    result[undefined] = pd.NA
    return result


# --------------------------------------------------------------------------------------------------
# Input checks
# --------------------------------------------------------------------------------------------------
def _listed(names, most=10):
    """First few names of a list, for error messages."""
    names = list(names)
    return ", ".join(map(str, names[:most])) + (", ..." if len(names) > most else "")


def _check_expression(cells, genes):
    """Stop if a gene has missing or infinite values in these cells, and name the genes."""
    # Missing values would be ranked as the highest expression.
    bad = [gene for gene in genes if cells[gene].isna().any() or not np.isfinite(cells[gene].to_numpy(float)).all()]
    if bad:
        raise ValueError(f"missing or infinite expression values in {len(bad)} gene(s): {_listed(bad)}")


def _check_time_points(setting, time_points):
    """Stop if the number of time points does not fit the setting."""
    n = len(time_points)
    given = f"{n} {'was' if n == 1 else 'were'} given" + (f": {_listed(time_points)}" if n else "")
    if setting == "two_time_points":
        if n != 2 or time_points[0] == time_points[1]:
            hint = ('For one time point, use setting="single_time_point".' if n < 2 else
                    "The two time points are the same." if n == 2 else "Call infer_with_twinfer once per pair of time points.")
            raise ValueError(f'setting="two_time_points" needs exactly two different time points, but {given}. {hint}')
    elif n != 1:
        separate = (f"To analyse each time point separately, call infer_with_twinfer once per time point (time_points=[{time_points[0]!r}], "
                    f"then time_points=[{time_points[1]!r}]{', ...' if n > 2 else ''}). " if n else "")
        raise ValueError(f'setting="{setting}" needs exactly one time point, but {given}. {separate}'
                         'To compare two time points, use setting="two_time_points".')


def _check_measured_once(cells):
    """Stop if a cell appears more than once. Cells are told apart by cell_id or, without it, by replicate (which sister)."""
    name = next((column for column in ("cell_id", "replicate") if column in cells.columns), None)
    if name is None:
        return
    repeated = cells.duplicated(["clone_id", name], keep=False)
    if repeated.any():
        first = cells.loc[repeated, ["clone_id", name]].iloc[0]
        raise ValueError(f"{int(repeated.sum())} of {len(cells)} rows are cells that appear more than once (same clone_id and {name}, for example clone "
                         f"{first['clone_id']}, {name} {first[name]}). With two time points every cell must be measured only once. For a simulation, first choose "
                         "the measured cells: twinfer.simulation.sample_cells.sample_cells_once(table, time_points)"
                         + ("" if name == "cell_id" else ". For real data, remove the replicate column if it does not tell sister cells apart"))


# --------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------
def expressed_fraction(values):
    """Fraction of cells that express each gene (value above 0), for one gene or for each column of a cells x genes array."""
    return (np.asarray(values, float) > 0).mean(axis=0)


def _label_sisters(table, time_points):
    """Check that every clone has both sisters at each time point, and rename the sisters 1 and 2.

    The replicate column may use any two labels (1/2, 0/1, A/B), as long as every clone has the same two, once each.
    Returns the rows of these time points.
    """
    rows = table[table["time_step"].isin(time_points)]
    _check_clone_ids(rows["clone_id"].to_numpy())
    if rows["replicate"].isna().any():
        raise ValueError(f"{int(rows['replicate'].isna().sum())} of {len(rows)} cells have no replicate label")
    labels = list(pd.unique(rows["replicate"]))
    if len(labels) != 2:
        raise ValueError(f"the replicate column must have exactly two labels, the same two in every clone (e.g. 1 and 2, or A and B); found {_listed(labels)}")
    # Labels of different types, such as 1 and "B", cannot be sorted directly.
    try:
        labels = sorted(labels)
    except TypeError:
        labels = sorted(labels, key=str)
    second = (rows["replicate"] == labels[1]).to_numpy().astype(int)
    clone_index, clones = pd.factorize(rows["clone_id"])
    # Count the cells of every clone at each time point with each label; each count must be 1.
    n_cells = np.zeros((len(clones), len(time_points), 2), dtype=int)
    for k, time_step in enumerate(time_points):
        at_time = (rows["time_step"] == time_step).to_numpy()
        np.add.at(n_cells, (clone_index[at_time], k, second[at_time]), 1)
    wrong = (n_cells != 1).any(axis=(1, 2))
    if wrong.any():
        raise ValueError(f"{int(wrong.sum())} of {len(clones)} clones do not have exactly one cell of each replicate label ({labels[0]} and {labels[1]}) "
                         f"at time point {' and '.join(map(str, time_points))}; the first ones are {_listed(clones[wrong], 5)}")
    return rows.assign(replicate=second + 1)


def sister_arrays(table, genes, time_step):
    """Arrange a table into one array per gene, with a row per clone and a column per sister.

    table has the columns clone_id, replicate, time_step and one column per gene. Returns the sorted clone ids and a dictionary
    {gene: array of shape (N, 2)} for the cells at `time_step`. Raises ValueError if a sister or an expression value is missing.
    """
    # After sorting, the two sisters of a clone are neighbouring rows.
    rows = _label_sisters(table, [time_step]).sort_values(["clone_id", "replicate"])
    _check_expression(rows, genes)
    n = rows["clone_id"].nunique()
    return rows["clone_id"].values[::2], {gene: rows[gene].values.reshape(n, 2) for gene in genes}


def save_result(result, path, settings=None):
    """Save a result table. The file ending sets the format: .csv, .csv.gz, .tsv, .tsv.gz or .parquet.

    settings: optional dictionary, saved next to the table as <name>_settings.json. Missing folders are created. Returns the paths written.
    """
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
        # The settings are kept with the table so that the run can be repeated.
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
