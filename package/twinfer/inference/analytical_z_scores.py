"""Analytical part of the inference: the correlations, their standard deviations and the z-scores, each from a formula.

What the scores mean is explained at the top of `coexpression_decomposition_z_scores`; the derivation is in
docs/coexpression_decomposition_derivation.ipynb.

Formulas for N twin pairs (ranks are taken over all 2N cells)
    z_rho        rho / sqrt((1 + h_x h_y) / (2N))
    z_rho_s      sign(rho) rho_s / sqrt((1 + rho^2 + h_x h_y) / (2N))
    z_rho_Delta  rho_Delta / sigma_rho_Delta, where d_x and d_y are the rank differences between the sisters and
                 sigma_rho_Delta = sqrt(sum d_x^2 d_y^2 / (sum d_x^2 sum d_y^2))    variance="exact" (default)
                 sigma_rho_Delta = 1 / sqrt(N)                                      variance="normal_approximation"
Negative h values count as 0 in these standard deviations.

Formulas for clones of any size (n_c = cells in clone c; every clone has the same total weight)
    sigma_rho    sqrt(sum_c [1/n_c + (1 - 1/n_c) h_x h_y]) / N_clones
    sigma_rho_s  sqrt(sum_c [1 + rho^2 + (n_c - 2)(h_x + h_y) + (n_c^2 - 3 n_c + 3) h_x h_y] / (n_c (n_c - 1))) / N_twin_clones
    sigma_rho_Delta      sqrt(sum_c 4 SS_x,c SS_y,c / (n_c - 1)^3 / (D_x D_y))      variance="exact"; SS_x,c = spread of the ranks of X in clone c,
                                                                            D_x = sum_c 2 SS_x,c / (n_c - 1)
                 sqrt(sum_c 1 / (n_c - 1)) / N_twin_clones                  variance="normal_approximation"
With two cells in every clone they are the formulas above.

Formulas for the twin cross-correlation part (M clones with cells at both times; every pair of a cell at the first and a cell at the second time counts)
    rho_dag      mean over the clones of (mean rank of X at the first time) x (mean rank of Y at the second time), with standardised ranks
    sigma_rho_dag    sqrt(V_x V_y / (M - 1)), where V is the variance of these clone means; 1 / sqrt(M - 1) with one cell per clone and time

When few clones contribute to rho_Delta, its z-score does not follow a bell curve. n_eff counts the clones that really contribute; below
N_EFF_MIN the p-value comes from shuffling the cells within each clone instead.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

from twinfer.inference.numerical_z_scores import SHUFFLE_MAX, exact_shuffle_p_rho_Delta

# Results of twin_stats
STAT_COLUMNS = ["z_rho", "z_rho_s", "z_rho_Delta", "h_x", "h_y", "rho", "rho_s", "sigma_rho", "rho_Delta"]
# Ways to compute the standard deviation of rho_Delta
VARIANCES = ("exact", "normal_approximation")
DEFAULT_VARIANCE = "exact"
# Below this many contributing clones, the p-value of rho_Delta comes from shuffles
N_EFF_MIN = 20
# Text that a missing clone id turns into when labels are converted to text
MISSING_CLONE_LABELS = {"", "nan", "none", "<na>"}


# --------------------------------------------------------------------------------------------------
# Checks and ranks
# --------------------------------------------------------------------------------------------------
def _check_variance(variance):
    """Stop if `variance` is not a known option."""
    if variance not in VARIANCES:
        raise ValueError(f"variance must be one of {VARIANCES}")


def _check_clone_ids(clone):
    """Stop if a cell has no clone id (missing, blank, or the text "nan")."""
    clone = np.asarray(clone)
    if clone.dtype.kind in "iub":
        return
    # Without this check, all cells without a clone would be treated as one large clone.
    missing = pd.isna(clone)
    if not missing.any() and clone.dtype.kind in "OUS":
        labels = [label for label in pd.unique(pd.Series(clone)) if isinstance(label, str) and label.strip().lower() in MISSING_CLONE_LABELS]
        missing = np.isin(clone.astype(str), labels) if labels else missing
    if missing.any():
        raise ValueError(f"{int(missing.sum())} of {len(clone)} cells have no clone id: remove them before the inference")


def _check_finite(*arrays):
    """Stop if an expression array has missing or infinite values."""
    if not all(np.isfinite(values).all() for values in arrays):
        raise ValueError("the expression values contain missing (NaN) or infinite values")


def drop_singletons(clone):
    """True for every cell whose clone has at least two cells.

    Use cells of one time point only: a clone with one cell at each of two time points would otherwise look like a pair.
    """
    clone = np.asarray(clone)
    _check_clone_ids(clone)
    _, inverse, counts = np.unique(clone, return_inverse=True, return_counts=True)
    return counts[inverse] >= 2


def average_rank(values):
    """Rank the values from 1 to n; equal values share their average rank."""
    # Equal values form a group; the group gets the middle of the ranks it covers.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - counts + (counts + 1) / 2)[inverse]


def weighted_ranks(values, weights):
    """Rank the values when cells carry different weights: the total weight of all smaller values plus half the weight of equal ones."""
    _, inverse = np.unique(values, return_inverse=True)
    # Equal values form a group; the group gets the middle of the weight it covers.
    tie_weight = np.bincount(inverse, weights=weights)
    return (np.cumsum(tie_weight) - tie_weight + 0.5 * tie_weight)[inverse]


# --------------------------------------------------------------------------------------------------
# Twin pairs
# --------------------------------------------------------------------------------------------------
def twin_stats(x, y, variance=DEFAULT_VARIANCE, max_shuffles=SHUFFLE_MAX, seed=0):
    """Score two genes measured in N twin pairs. Every result is NaN if one of the genes never varies.

    Parameters
    ----------
    x, y : arrays of shape (N, 2)
        Expression of the two genes. Each row is a twin pair, each column a sister.
    variance : {"exact", "normal_approximation"}
        How the standard deviation of rho_Delta is computed (formulas at the top of this file).
    max_shuffles : int
        Largest number of shuffles for the p-value of rho_Delta when few pairs contribute.
    seed : int
        Seed of these shuffles.

    Returns
    -------
    dict
        z_rho, z_rho_s, z_rho_Delta   the three z-scores
        rho, rho_s, rho_Delta         the correlations they are built from
        h_x, h_y                      similarity of the sisters in each gene; negative values are chance and are returned as 0
        sigma_rho                     standard deviation of rho
        With variance="exact" also sigma_rho_Delta and sigma_rho_s (standard deviations), n_eff (pairs that really contribute to rho_Delta),
        p_rho_Delta (its p-value) and n_shuffles_used (shuffles used; 0 = no shuffles needed).
    """
    _check_variance(variance)
    _check_finite(x, y)
    # A gene that never varies has no correlation.
    if x.std() == 0 or y.std() == 0:
        exact_only = {"sigma_rho_Delta": np.nan, "n_eff": np.nan, "p_rho_Delta": np.nan, "n_shuffles_used": 0.0, "sigma_rho_s": np.nan} if variance == "exact" else {}
        return {name: np.nan for name in STAT_COLUMNS} | exact_only
    with np.errstate(all="ignore"):
        return _twin_stats(x, y, variance, max_shuffles, seed)


def _twin_stats(x, y, variance, max_shuffles, seed):
    """The calculation of `twin_stats`, for two genes that vary."""
    n = len(x)
    # Rank all cells of both sisters together, then centre the ranks at 0.
    rx = average_rank(x.ravel()).reshape(n, 2)
    ry = average_rank(y.ravel()).reshape(n, 2)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    # Average over the two sisters, then over the pairs.
    mean_product = lambda a, b: ((a * b).sum(1) / 2).mean()
    norm = np.sqrt(mean_product(rx, rx) * mean_product(ry, ry))
    # Same cell: X and Y of the same sister. This is rho-hat of the paper (all cells are twins here).
    rho_hat = ((rx[:, 0] * ry[:, 0] + rx[:, 1] * ry[:, 1]) / 2).mean() / norm
    # Across sisters: X of one sister with Y of the other. This is rho_s.
    rho_s = ((rx[:, 0] * ry[:, 1] + rx[:, 1] * ry[:, 0]) / 2).mean() / norm
    # How similar the sisters are in each gene. Negative values are chance and count as 0.
    h_x = max(0., (rx[:, 0] * rx[:, 1]).mean() / mean_product(rx, rx))
    h_y = max(0., (ry[:, 0] * ry[:, 1]).mean() / mean_product(ry, ry))
    # Standard deviations of the correlations when there is no effect.
    sigma_rho = np.sqrt((0.5 + 0.5 * h_x * h_y) / n)
    sigma_rho_Delta = 1 / np.sqrt(n)
    # Differences between the sisters: what they share cancels out.
    dx, dy = rx[:, 0] - rx[:, 1], ry[:, 0] - ry[:, 1]
    rho_Delta = (dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum())
    sigma_rho_s = np.sqrt((1 + rho_hat * rho_hat + h_x * h_y) / (2 * n))
    extra = {}
    # Twin pairs are clones of two cells, so the general function gives the exact values.
    if variance == "exact":
        ex = clone_twin_stats(np.asarray(x, float).ravel(), np.asarray(y, float).ravel(), np.repeat(np.arange(n), 2), variance="exact",
                              include_singletons=True, seed=seed, max_shuffles=max_shuffles)
        sigma_rho_Delta = ex["sigma_rho_Delta"]
        extra.update(sigma_rho_Delta=sigma_rho_Delta, n_eff=ex["n_eff"], p_rho_Delta=ex["p_rho_Delta"], n_shuffles_used=ex["n_shuffles_used"],
                     sigma_rho_s=sigma_rho_s)
    return dict(**extra,
        z_rho=rho_hat / sigma_rho,
        z_rho_s=np.sign(rho_hat) * rho_s / sigma_rho_s,
        z_rho_Delta=rho_Delta / sigma_rho_Delta,
        h_x=h_x, h_y=h_y, rho=rho_hat, rho_s=rho_s, sigma_rho=sigma_rho,
        rho_Delta=rho_Delta)


# --------------------------------------------------------------------------------------------------
# Clones of any size
# --------------------------------------------------------------------------------------------------
class CloneStructure:
    """Everything that depends only on which cell belongs to which clone, so that it is computed once for all genes.

    clone: one clone label per cell, for cells of one time point.

        w                       weight of each cell, 1 / clone size
        N1, Nt                  number of clones; number of clones with at least two cells
        ia, ib, wp              the two cells of every pair within a clone, and the weight of the pair
        A_rho, B_rho            sums over the clones used in the standard deviation of rho
        a0, a1, a2              sums over the clones used in the standard deviation of rho_s
        sigma_rho_Delta                 standard deviation of rho_Delta with variance="normal_approximation"
        twin_sizes, twin_members   size and cells of every clone with at least two cells
    """
    def __init__(self, clone):
        """Build the structure from one clone label per cell."""
        clone = np.asarray(clone)
        _check_clone_ids(clone)
        labels, inverse = np.unique(clone, return_inverse=True)
        size = np.bincount(inverse).astype(float)
        self.n_cells = len(clone)
        # Every clone counts the same, so each of its n cells has weight 1/n.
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
        # All pairs of cells within each clone. The pairs of one clone share a total weight of 1.
        for start, n in zip(starts[twin], size[twin].astype(int)):
            i, j = np.triu_indices(n, 1)
            ia.append(order[start + i]); ib.append(order[start + j]); wp.append(np.full(len(i), 1.0 / (n * (n - 1) / 2)))
        self.ia, self.ib, self.wp = np.concatenate(ia), np.concatenate(ib), np.concatenate(wp)
        # Clone of every cell, and clone of every pair.
        self.clone_of_cell = inverse
        self.twin_clone_of_pair = np.repeat(np.arange(self.Nt), pairs_per_clone.astype(int))
        # Sums over the clones for the standard deviations (formulas at the top of this file).
        self.A_rho, self.B_rho = float((1.0 / size).sum()), float((1.0 - 1.0 / size).sum())
        self.a0 = float((1 / (2 * pairs_per_clone)).sum())
        self.a1 = float(((n_twin - 2) / (2 * pairs_per_clone)).sum())
        self.a2 = float(((n_twin ** 2 - 3 * n_twin + 3) / (2 * pairs_per_clone)).sum())
        self.sigma_rho_Delta = np.sqrt((1.0 / (n_twin - 1)).sum()) / self.Nt
        # Needed for the exact standard deviation and the shuffles.
        self.twin_sizes = n_twin
        self.twin_members = [order[start:start + n] for start, n in zip(starts[twin], size[twin].astype(int))]
        # First set of shuffles, shared by all gene pairs and made when first needed.
        self._shuffle_bank = None


def _gene_block(structure, values):
    """Prepare what is needed once per gene (values: cells x genes): the ranks, their spread, the differences within clones, and h.

    A gene that never varies gets NaN for its spread and h, so that all its scores are NaN.
    """
    s = structure
    # Ranks over all cells, each clone with the same total weight.
    R = np.stack([weighted_ranks(values[:, j], s.w) for j in range(values.shape[1])], 1)
    # Ranks of the two cells of every pair, centred at 0.
    mu = (s.wp[:, None] * 0.5 * (R[s.ia] + R[s.ib])).sum(0) / s.Nt
    ra, rb = R[s.ia] - mu, R[s.ib] - mu
    M = (s.wp[:, None] * 0.5 * (ra ** 2 + rb ** 2)).sum(0)
    # Similarity of the cells of a clone; negative values are chance and are set to 0.
    h = np.maximum(0.0, (s.wp[:, None] * ra * rb).sum(0) / M)
    # Centred ranks of the single cells, for rho.
    Rc = R - (s.w[:, None] * R).sum(0) / s.w.sum()
    # Differences within the pairs, for rho_Delta; Cd below sums their squares per clone.
    d = ra - rb
    v, dd = (s.w[:, None] * Rc ** 2).sum(0), (s.wp[:, None] * d ** 2).sum(0)
    # A gene that never varies has no correlation. Its spread should be 0, but rounding can leave a tiny number that would give a score.
    v[np.ptp(values, axis=0) == 0] = np.nan
    constant_in_twins = np.ptp(values[np.concatenate(s.twin_members)], axis=0) == 0
    for spread in (M, h, dd):
        spread[constant_in_twins] = np.nan
    Gp = sparse.csr_matrix((np.ones(len(s.wp)), (s.twin_clone_of_pair, np.arange(len(s.wp)))), shape=(s.Nt, len(s.wp)))
    return dict(ra=ra, rb=rb, M=M, h=h, Rc=Rc, v=v, d=d, dd=dd, R=R, Cd=np.asarray(Gp @ d ** 2))


def _pair_matrices(s, bx, by, variance="normal_approximation"):
    """Combine two sets of prepared genes into the correlations and z-scores of every pair: {name: array genes of X x genes of Y}."""
    wp, w = s.wp[:, None], s.w[:, None]
    # Same cell, over all cells given to this function. This is rho of the paper if they include cells without a sister.
    rho = ((bx["Rc"] * w).T @ by["Rc"]) / np.sqrt(np.outer(bx["v"], by["v"]))
    norm = np.sqrt(np.outer(bx["M"], by["M"]))
    # Same cell, over the clones with at least two cells. This is rho-hat of the paper; equal to rho unless singletons are included.
    rho_hat = 0.5 * ((bx["ra"] * wp).T @ by["ra"] + (bx["rb"] * wp).T @ by["rb"]) / norm
    # Across two cells of a clone: X of one with Y of the other. This is rho_s.
    rho_s = 0.5 * ((bx["ra"] * wp).T @ by["rb"] + (bx["rb"] * wp).T @ by["ra"]) / norm
    # Differences between two cells of a clone: what they share cancels out.
    rho_Delta = ((bx["d"] * wp).T @ by["d"]) / np.sqrt(np.outer(bx["dd"], by["dd"]))
    hx, hy = bx["h"][:, None], by["h"][None, :]
    # Standard deviations when there is no effect (formulas at the top of this file).
    sigma_rho = np.sqrt(s.A_rho + s.B_rho * hx * hy) / s.N1
    sigma_rho_s = np.sqrt((1 + rho_hat ** 2) * s.a0 + (hx + hy) * s.a1 + hx * hy * s.a2) / s.Nt
    sigma_rho_Delta = np.full(rho_hat.shape, s.sigma_rho_Delta)
    extra = {}
    # Exact standard deviation: clones that vary more count more. n_eff is the number of clones that really contribute.
    if variance == "exact":
        a = 4.0 / (s.twin_sizes ** 2 * (s.twin_sizes - 1) ** 3)
        sum_v = (bx["Cd"] * a[:, None]).T @ by["Cd"]
        sum_v2 = (bx["Cd"] ** 2 * a[:, None] ** 2).T @ by["Cd"] ** 2
        with np.errstate(all="ignore"):
            sigma_rho_Delta = np.sqrt(sum_v / np.outer(bx["dd"], by["dd"]))
            extra["n_eff"] = sum_v ** 2 / sum_v2
    return dict(rho=rho, rho_s=rho_s, rho_Delta=rho_Delta,
                h_x=np.broadcast_to(hx, rho_hat.shape), h_y=np.broadcast_to(hy, rho_hat.shape),
                sigma_rho=sigma_rho, sigma_rho_s=sigma_rho_s, sigma_rho_Delta=sigma_rho_Delta,
                z_rho=rho / sigma_rho, z_rho_s=np.sign(rho_hat) * rho_s / sigma_rho_s, z_rho_Delta=rho_Delta / sigma_rho_Delta, **extra)


def clone_twin_stats_matrix(X, Y, clone, chunk_x=None, chunk_y=None, keys=None, variance=DEFAULT_VARIANCE, include_singletons=False, seed=0,
                            max_shuffles=SHUFFLE_MAX):
    """Score every gene in X against every gene in Y, for clones of any size at one time point.

    Parameters
    ----------
    X, Y : arrays, cells x genes
        Expression, already normalised.
    clone : array
        One clone label per cell.
    chunk_x, chunk_y : int, optional
        Number of genes handled at once; smaller values need less memory.
    keys : list of str, optional
        Which results to return (default: all).
    variance : {"exact", "normal_approximation"}
        How the standard deviation of rho_Delta is computed (formulas at the top of this file).
    include_singletons : bool
        False (default): only clones with at least two cells are used. True: the other cells also count for rho and the ranks.
    seed, max_shuffles : int
        Seed and largest number of the shuffles for the p-value of rho_Delta when few clones contribute.

    Returns
    -------
    dict of arrays, genes of X x genes of Y
        rho, rho_s, rho_Delta, h_x, h_y, their standard deviations sigma_rho, sigma_rho_s, sigma_rho_Delta and the z-scores z_rho,
        z_rho_s, z_rho_Delta. With variance="exact" also n_eff, p_rho_Delta and n_shuffles_used (see `twin_stats`).
    """
    _check_variance(variance)
    X, Y, clone = np.asarray(X, float), np.asarray(Y, float), np.asarray(clone)
    _check_finite(X, Y)
    if not include_singletons:
        keep = drop_singletons(clone)
        X, Y, clone = X[keep], Y[keep], clone[keep]
    s = CloneStructure(clone)
    step_x, step_y = chunk_x or X.shape[1], chunk_y or Y.shape[1]
    out = {}
    # Work in blocks of genes to limit the memory.
    for a in range(0, X.shape[1], step_x):
        bx = _gene_block(s, X[:, a:a + step_x])
        for b in range(0, Y.shape[1], step_y):
            by = _gene_block(s, Y[:, b:b + step_y])
            res = _pair_matrices(s, bx, by, variance)
            # p-value of rho_Delta: from the bell curve, or from shuffles when few clones contribute.
            if variance == "exact":
                with np.errstate(all="ignore"):
                    p = 2 * norm.sf(np.abs(res["z_rho_Delta"]))
                n_shuffles_used = np.zeros(p.shape)
                for i, j in zip(*np.nonzero(np.isfinite(res["n_eff"]) & (res["n_eff"] < N_EFF_MIN))):
                    p[i, j], n_shuffles_used[i, j] = exact_shuffle_p_rho_Delta(s, bx["R"][:, i], by["R"][:, j], seed, (a + i, b + j), max_shuffles)
                res["p_rho_Delta"], res["n_shuffles_used"] = p, n_shuffles_used
            for key in (keys or res):
                out.setdefault(key, np.empty((X.shape[1], Y.shape[1])))[a:a + step_x, b:b + step_y] = res[key]
    return out


def clone_twin_stats(x, y, clone, variance=DEFAULT_VARIANCE, include_singletons=False, seed=0, max_shuffles=SHUFFLE_MAX):
    """Score one gene pair in clones of any size: x, y and clone have one value per cell. Returns the results of `clone_twin_stats_matrix` as numbers."""
    out = clone_twin_stats_matrix(np.asarray(x, float)[:, None], np.asarray(y, float)[:, None], clone, variance=variance,
                                  include_singletons=include_singletons, seed=seed, max_shuffles=max_shuffles)
    return {key: float(np.asarray(value).ravel()[0]) for key, value in out.items()}


# --------------------------------------------------------------------------------------------------
# Two time points
# --------------------------------------------------------------------------------------------------
def _clone_mean_ranks(values, clone_index, n_clones):
    """Mean centred rank of every clone for each gene (clones x genes), and the summed variance of the ranks of each gene.

    values: cells x genes. clone_index: clone number of each cell. Every clone has the same total weight. A gene that never varies gets NaN.
    """
    weight = 1.0 / np.bincount(clone_index, minlength=n_clones)[clone_index]
    means, spread = np.empty((n_clones, values.shape[1])), np.full(values.shape[1], np.nan)
    for j in range(values.shape[1]):
        ranks = weighted_ranks(values[:, j], weight)
        ranks = ranks - (weight * ranks).sum() / n_clones
        means[:, j] = np.bincount(clone_index, weights=weight * ranks, minlength=n_clones)
        if np.ptp(values[:, j]) > 0:
            spread[j] = (weight * ranks ** 2).sum()
    return means, spread


def twin_cross_correlation(ranks_t1, ranks_t2, spread_t1, spread_t2):
    """Twin cross-correlation rho_dag of one gene at the first time (t1) with one gene at the second time (t2), and its z-score.

    ranks_t1, ranks_t2: mean rank of every clone at its time (from `_clone_mean_ranks`), in the same order of clones. spread_t1, spread_t2: the
    summed variances returned with them. The standard deviation is the exact one for shuffling which clone at t2 belongs to which clone at t1.
    Returns (rho_dag, sigma_rho_dag, z_rho_dag).
    """
    scale = np.sqrt(spread_t1 * spread_t2)
    rho_dag = (ranks_t1 * ranks_t2).sum() / scale
    sigma_rho_dag = np.sqrt((ranks_t1 ** 2).sum() * (ranks_t2 ** 2).sum() / (len(ranks_t1) - 1)) / scale
    with np.errstate(divide="ignore", invalid="ignore"):
        return rho_dag, sigma_rho_dag, rho_dag / sigma_rho_dag
