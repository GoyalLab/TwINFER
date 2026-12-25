"""Numerical part of the inference: z-scores and p-values found by repeating a calculation many times instead of by a formula.

Always used by `infer_with_twinfer`
    p-value of rho_Delta when few clones contribute    shuffle one gene among the cells of each clone
    p-value of the direction (delta)                   shuffle which late clone belongs to which early clone
    z-score of |rho_dag| - |rho_s|                     jackknife: leave out one clone at a time (direction test, below)

Used with method="numerical", instead of the formulas in `analytical_z_scores`. Each makes many data sets without the effect, and
z = (measured value - their mean) / their standard deviation
    z_rho          shuffle gene Y between clones of the same size. The cells of a clone stay together, so h_x and h_y do not change
    z_rho_s        bootstrap: draw the clones again with weights that make rho_s 0 and keep rho, h_x and h_y
    z_rho_Delta    shuffle gene Y among the cells of each clone
    z_dag          shuffle which late clone belongs to which early clone
The bootstrap is unreliable for genes detected in few cells: few clones carry the information, and its standard deviation can be too small.

Direction test: does gene X early predict gene Y late better than the state shared by the clone explains?

The cross-time correlation rho_dag compares X in cells at the first time with Y in cells of the same clone at the second time. A shared
state alone also makes the two correlate, about as much as rho_s at the second time. The test therefore uses the difference

    D = |rho_dag| - |rho_s|        z = D / standard error of D        (equation S13)

The standard error is a jackknife: leave out one clone, rank the remaining cells again, compute D again, and repeat for every clone. The
more D changes, the larger its error. A clone used in both correlations is left out of both at once.

Clones can have any size. Every pair of cells within a clone counts, and every clone has the same total weight:
    rho_dag    each cell at the first time with each cell of its clone at the second time
    rho_s      each cell with every other cell of its clone, at the second time
"""
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import least_squares
from scipy.special import softmax

# Shuffles for the p-value of rho_Delta. Start with the first number. Add the last number at a time, up to the second, while fewer than
# SHUFFLE_MIN_EVENTS shuffles are as large as the real value: only small p-values need many shuffles.
SHUFFLE_START, SHUFFLE_MAX, SHUFFLE_CHUNK = 10_000, 100_000, 10_000
SHUFFLE_MIN_EVENTS = 10
# Bootstrap: largest error allowed in each of the four correlations
FIT_TOL = 1e-8
# Bootstrap: halvings used to find the fraction of rho that can be kept
BISECTION_STEPS = 8


# --------------------------------------------------------------------------------------------------
# Shuffles
# --------------------------------------------------------------------------------------------------
def _draw_permutations(rng, sizes_by_group, n_draws):
    """Draw many random orders of the cells within each clone at once.

    Returns {"signs": +1 or -1 for every shuffle and clone of two cells, n: random orders for the clones of n > 2 cells}.
    """
    out = {}
    for n, k in sizes_by_group.items():
        if k == 0:
            continue
        # Swapping the two cells of a pair only changes the sign of its term.
        if n == 2:
            out["signs"] = rng.choice(np.array([-1, 1], np.int8), size=(n_draws, k))
        else:
            # Sorting random numbers gives a random order.
            out[n] = rng.random((n_draws, k, n), dtype=np.float32).argsort(axis=2).astype(np.int16)
    return out


def _null_sums(perms, twin_terms, groups):
    """Value of the rho_Delta sum in every shuffle.

    twin_terms: positions of the clones of two cells and their terms. groups: {n: positions, x ranks and y ranks of the clones of n cells}.
    """
    pos2, t2 = twin_terms
    n_draws = next(iter(perms.values())).shape[0]
    null = np.zeros(n_draws)
    # Clones of two cells: random signs.
    if len(pos2):
        null += perms["signs"][:, pos2].astype(np.float64) @ t2
    # Larger clones: Y in the shuffled order.
    for n, (pos, xt, yt) in groups.items():
        if len(pos):
            yp = np.take_along_axis(np.broadcast_to(yt, (n_draws,) + yt.shape), perms[n][:, pos, :].astype(np.intp), axis=2)
            null += 2.0 / (n - 1) * np.einsum("bkn,kn->b", yp, xt)
    return null


def exact_shuffle_p_rho_Delta(structure, rx, ry, seed=0, key=(0, 0), max_shuffles=SHUFFLE_MAX):
    """p-value of rho_Delta from shuffling one gene among the cells of each clone (two-sided).

    If the two genes are unrelated within clones, it does not matter which cell of a clone has which value of Y. The p-value is the share of
    shuffles that give a sum at least as large as the real one: (1 + number as large) / (1 + number of shuffles).

    Parameters
    ----------
    structure : CloneStructure
    rx, ry : arrays
        Ranks of the two genes, one value per cell.
    seed, key : int, tuple of int
        Make the shuffles repeatable; key tells the gene pairs apart.
    max_shuffles : int
        Largest number of shuffles. The smallest possible p-value is 1 / (max_shuffles + 1).

    Returns
    -------
    (p-value, number of shuffles); (NaN, 0) if no clone varies in both genes.
    """
    s = structure
    # The first shuffles are made once and used for every gene pair.
    if s._shuffle_bank is None:
        sizes = pd.Series(s.twin_sizes.astype(int))
        s._shuffle_index = {n: np.flatnonzero(sizes.values == n) for n in np.unique(sizes.values)}
        s._shuffle_bank = _draw_permutations(np.random.default_rng([seed, 2026, 11, 22]),
                                             {n: len(ix) for n, ix in s._shuffle_index.items()}, SHUFFLE_START)
    rank_in_group = {n: pd.Series(np.arange(len(ix)), index=ix) for n, ix in s._shuffle_index.items()}
    # Real value, summed over the clones in which both genes vary; other clones add 0 in every shuffle.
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
    # The small margin keeps shuffles equal to the real value from being missed by rounding.
    bound = abs(obs) * (1 - 1e-12)
    events = int((np.abs(_null_sums(s._shuffle_bank, twin_terms, groups)) >= bound).sum()); n_shuffles = SHUFFLE_START
    # Very small p-value: add shuffles until enough are as large as the real value, or the maximum is reached.
    if events < SHUFFLE_MIN_EVENTS and n_shuffles < max_shuffles:
        rng = np.random.default_rng([seed, int(key[0]), int(key[1]), 1])
        sub2 = (np.arange(len(twin_terms[0])), twin_terms[1])
        subg = {n: (np.arange(len(p_)), x_, y_) for n, (p_, x_, y_) in groups.items()}
        sizes = {2: len(sub2[0])} | {n: len(p_) for n, (p_, _, _) in subg.items()}
        while events < SHUFFLE_MIN_EVENTS and n_shuffles < max_shuffles:
            perms = _draw_permutations(rng, sizes, SHUFFLE_CHUNK)
            events += int((np.abs(_null_sums(perms, sub2, subg)) >= bound).sum()); n_shuffles += SHUFFLE_CHUNK
    return (1 + events) / (n_shuffles + 1), n_shuffles


def shuffle_direction(xa, ya, xb, yb, norm_xy, norm_yx, n_permutations, rng):
    """Test the difference of the two cross-time correlations, |rho_dag_xy| - |rho_dag_yx|, for one gene pair.

    Which late clone belongs to which early clone is shuffled: this breaks the pairs and keeps everything else.

    Parameters
    ----------
    xa, ya, xb, yb : arrays
        Mean rank of every clone for genes X and Y at the first (a) and second (b) time.
    norm_xy, norm_yx : float
        Sums of products are divided by these to give the correlations.
    n_permutations : int
    rng : numpy RandomState

    Returns
    -------
    delta (the difference), p_delta (two-sided p-value), z_gamma (its z-score; NaN if the shuffles do not vary)
    """
    n_cross = len(xa)
    delta = abs((xa * yb).sum() / norm_xy) - abs((ya * xb).sum() / norm_yx)
    null = np.empty(n_permutations)
    for k in range(n_permutations):
        perm = rng.permutation(n_cross)
        null[k] = abs((xa * yb[perm]).sum() / norm_xy) - abs((ya * xb[perm]).sum() / norm_yx)
    p_delta = (1 + np.sum(np.abs(null) >= abs(delta))) / (n_permutations + 1)
    null_sd = null.std(ddof=1) if n_permutations > 1 else 0.
    return delta, p_delta, (delta - null.mean()) / null_sd if null_sd > 0 else np.nan


# --------------------------------------------------------------------------------------------------
# Numerical z-scores (method="numerical")
# --------------------------------------------------------------------------------------------------
class _RunningSpread:
    """Mean and standard deviation of many draws, one per gene pair, without storing the draws."""
    def __init__(self):
        self.n, self.total, self.squares = 0, 0.0, 0.0

    def add(self, draw):
        self.n += 1
        self.total = self.total + draw
        self.squares = self.squares + draw ** 2

    def result(self):
        """(mean, standard deviation); the standard deviation is NaN where the draws do not vary."""
        mean = self.total / self.n
        variance = (self.squares - self.n * mean ** 2) / (self.n - 1)
        # Differences at rounding level are not variation.
        return mean, np.sqrt(np.where(variance > 1e-20, variance, np.nan))


def shuffle_nulls(structure, block_x, block_y, n_draws, seed=0):
    """rho and rho_Delta of every gene pair when the two genes are unrelated, by shuffling gene Y.

    Parameters
    ----------
    structure : CloneStructure
        Clones of two or more cells. A clone that is the only one of its size cannot be shuffled for rho and then adds the same to every draw.
    block_x, block_y : dict
        The prepared genes (`_gene_block` in `analytical_z_scores`).
    n_draws, seed : int
        Number of shuffles, and the seed that makes them repeatable. All gene pairs share the same shuffles.

    Returns
    -------
    {"rho": (mean, standard deviation), "rho_Delta": (mean, standard deviation)}, each an array genes of X x genes of Y
    """
    s = structure
    rng = np.random.default_rng(np.append(seed, 1))
    # Cells of all clones of one size: one row per clone.
    groups = [np.array([m for m in s.twin_members if len(m) == n]) for n in np.unique(s.twin_sizes)]

    def centred_in_clone(block):
        """Ranks minus the mean of their clone."""
        ranks = block["R"].copy()
        for cells in groups:
            ranks[cells] -= ranks[cells].mean(axis=1, keepdims=True)
        return ranks

    within_x, within_y = centred_in_clone(block_x), centred_in_clone(block_y)
    size = np.empty(s.n_cells)
    for cells in groups:
        size[cells] = cells.shape[1]
    # The shuffles change neither the ranks nor their spread, so only the sums of products are computed again.
    left_rho = (block_x["Rc"] * s.w[:, None]).T
    left_Delta = (within_x * (2 / (size - 1))[:, None]).T
    rho, rho_Delta = _RunningSpread(), _RunningSpread()
    with np.errstate(all="ignore"):
        scale_rho = np.sqrt(np.outer(block_x["v"], block_y["v"]))
        scale_Delta = np.sqrt(np.outer(block_x["dd"], block_y["dd"]))
        between, within = np.arange(s.n_cells), np.arange(s.n_cells)
        for _ in range(n_draws):
            for cells in groups:
                between[cells] = cells[rng.permutation(len(cells))]
                within[cells] = np.take_along_axis(cells, rng.random(cells.shape).argsort(axis=1), axis=1)
            rho.add(left_rho @ block_y["Rc"][between] / scale_rho)
            rho_Delta.add(left_Delta @ within_y[within] / scale_Delta)
        return {"rho": rho.result(), "rho_Delta": rho_Delta.result()}


def shuffle_cross_time_null(early, late, spread_early, spread_late, n_draws, seed=0):
    """rho_dag of every early gene with every late gene when the clones are unrelated: shuffle which late clone belongs to which early clone.

    early, late: mean rank of every clone (clones x genes); spread_early, spread_late: the values returned with them by `_clone_mean_ranks`.
    Returns (mean, standard deviation), each an array early genes x late genes.
    """
    rng = np.random.default_rng([seed, 2])
    draws = _RunningSpread()
    with np.errstate(all="ignore"):
        scale = np.sqrt(np.outer(spread_early, spread_late))
        for _ in range(n_draws):
            draws.add(early.T @ late[rng.permutation(len(late))] / scale)
        return draws.result()


def bootstrap_null_rho_s(x, y, clone, n_draws, seed=0):
    """rho_s of one gene pair when the genes share no state, for clones of any size. `bootstrap_rho_s` is the same for twin pairs.

    Parameters
    ----------
    x, y, clone : arrays
        One value per cell. Every clone needs at least two cells.
    n_draws, seed : int
        Number of draws, and the seed that makes them repeatable.

    Returns
    -------
    (mean, standard deviation, fraction of rho that could be kept). Raises ValueError if the weights cannot be found.
    """
    x, y, clone = (np.unique(values, return_inverse=True)[1].ravel() for values in (x, y, clone))
    size = np.bincount(clone)
    if size.min() < 2:
        raise ValueError("Every clone needs at least two cells.")
    n = len(size)
    pairs = size * (size - 1.0)

    def ranks(codes, weights):
        """Ranks of the cells, mean 0 and variance 1, when each clone counts as often as its weight."""
        mass = np.bincount(codes, weights=(weights / size)[clone])
        if np.count_nonzero(mass) < 2:
            raise ValueError("Cannot rank a constant gene in the weighted sample.")
        mass /= mass.sum()
        centred = np.cumsum(mass) - 0.5 * mass - 0.5
        return (centred / np.sqrt(mass @ centred ** 2))[codes]

    def per_clone(values):
        return np.bincount(clone, weights=values, minlength=n)

    def terms_of(weights):
        """What each clone adds to rho_s, rho, h_x and h_y (the four columns)."""
        rx, ry = ranks(x, weights), ranks(y, weights)
        sx, sy, sxy = per_clone(rx), per_clone(ry), per_clone(rx * ry)
        # The products of a cell with itself are taken out of the pairs between cells.
        return np.column_stack(((sx * sy - sxy) / pairs, sxy / size, (sx ** 2 - per_clone(rx ** 2)) / pairs, (sy ** 2 - per_clone(ry ** 2)) / pairs))

    p, info = _fit(terms_of, n)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for i in range(n_draws):
        counts = rng.multinomial(n, p)
        rx, ry = ranks(x, counts), ranks(y, counts)
        draws[i] = counts @ ((per_clone(rx) * per_clone(ry) - per_clone(rx * ry)) / pairs) / n
    sd = draws.std(ddof=1)
    if not sd > 0:
        raise ValueError("No variation in bootstrap rho_s, cannot standardize.")
    return draws.mean(), sd, info["rho_fraction"]


# --------------------------------------------------------------------------------------------------
# Jackknife: direction test
# --------------------------------------------------------------------------------------------------
class _RankedGene:
    """One gene in the cells of one time point, prepared for leaving out clones.

    clone: the clone number of each cell. Clones 0 to n_used - 1 enter the correlation; cells of higher-numbered clones only take part in the
    ranking. Every clone has a total weight of 1.
    """
    def __init__(self, values, clone, n_used, n_clones):
        """Sort the distinct values and list the cells of every clone."""
        size = np.bincount(clone, minlength=n_clones)
        self.clone, self.n_used = clone, n_used
        self.weight = 1.0 / size[clone]
        # Equal values share a rank, so ranks are computed once per distinct value.
        self.code = np.unique(values, return_inverse=True)[1].ravel()
        self.n_values = int(self.code.max()) + 1
        used = clone < n_used
        self.used_weight = self.weight * used
        self.weight_of_value = np.bincount(self.code, weights=self.weight)
        self.used_weight_of_value = np.bincount(self.code, weights=self.used_weight)
        # Multiplying ranks per value by this matrix gives the mean rank of each clone.
        self.to_clones = sparse.csr_matrix((self.weight[used], (self.code[used], clone[used])), shape=(self.n_values, n_used))
        # One row per clone with its cells, filled up with -1. The extra last row is what clone number -1 (no clone) points to.
        order = np.argsort(clone, kind="stable")
        starts = np.cumsum(size) - size
        self.cells = np.full((n_clones + 1, size.max()), -1)
        self.cells[clone[order], np.arange(len(clone)) - starts[clone[order]]] = order

    def rank_without(self, drops, n_left):
        """Rank again without some clones; each row of `drops` lists the clones to leave out together (-1 = none).

        n_left: number of clones still in the correlation, for each row of `drops`.
        Returns the centred rank of every value, the ranks of the left-out cells (0 for cells that were not in the correlation), the left-out
        cells, and the sum of squares of what remains.
        """
        cells = self.cells[drops].reshape(len(drops), -1)
        there = cells >= 0
        code = self.code[cells]
        rows = np.arange(len(drops))[:, None]
        # Take the weight of the left-out cells away, then rank: weight of all smaller values plus half the weight of equal ones.
        left = np.repeat(self.weight_of_value[None], len(drops), axis=0)
        which, position = np.nonzero(there)
        np.subtract.at(left, (which, code[which, position]), self.weight[cells[which, position]])
        ranks = np.cumsum(left, axis=1) - 0.5 * left
        # Centre the ranks on the cells that remain in the correlation.
        gone_weight = np.where(there, self.used_weight[cells], 0.0)
        total = ranks @ self.used_weight_of_value - (ranks[rows, code] * gone_weight).sum(axis=1)
        ranks -= (total / np.maximum(n_left, 1))[:, None]
        gone = np.where(gone_weight > 0, ranks[rows, code], 0.0)
        squares = ranks ** 2 @ self.used_weight_of_value - (gone ** 2 * gone_weight).sum(axis=1)
        return ranks, gone, cells, squares


def _leave_out(x, clone_x, y, clone_y, drops, n_used, n_clones, within_time):
    """Correlation of X and Y over the pairs of cells of each clone, with all clones and again without each group of clones.

    Parameters
    ----------
    x, clone_x, y, clone_y : arrays
        One value and one clone number per cell. Clones numbered n_used and above only take part in the ranking.
    drops : array
        Each row lists the clones to leave out together, filled up with -1.
    within_time : bool
        True: x and y are the same cells, and a cell is not paired with itself (rho_s). False: they are different cells (rho_dag).

    Returns
    -------
    array
        First the correlation with all clones, then one value per row of `drops`. NaN where a correlation is not defined.
    """
    gx, gy = _RankedGene(x, clone_x, n_used, n_clones), _RankedGene(y, clone_y, n_used, n_clones)
    # The mean product over all pairs of a clone is (mean rank of X) x (mean rank of Y). For pairs within one time point, the products of
    # each cell with itself are taken out: mean over pairs = n/(n - 1) x (product of the means) - (sum over the cells) / (n (n - 1)).
    if within_time:
        n = np.bincount(clone_x, minlength=n_clones).astype(float)
        n[n_used:] = 2.0
        clone_factor = np.append((n / (n - 1))[:n_used], np.zeros(n_clones - n_used + 1))
        cell_factor = np.where(clone_x < n_used, 1.0 / (n * (n - 1))[clone_x], 0.0)
    else:
        clone_factor = np.append(np.ones(n_used), np.zeros(n_clones - n_used + 1))
    # Counts have many equal values, so a table with the weight of every value pair is fast. Otherwise go through the clones.
    use_table = gx.n_values * gy.n_values <= max(256, 4 * len(x))
    if use_table:
        table = (gx.to_clones @ sparse.diags(clone_factor[:n_used]) @ gy.to_clones.T).toarray()
        if within_time:
            np.subtract.at(table, (gx.code, gy.code), cell_factor)
    # The first row leaves nothing out and gives the full correlation.
    drops = np.vstack((np.full((1, drops.shape[1]), -1, int), drops))
    result = np.empty(len(drops))
    # Work in batches to limit the memory.
    batch = max(1, 1_000_000 // max(gx.n_values, gy.n_values, n_used, len(x) if within_time else 1))
    for start in range(0, len(drops), batch):
        d = drops[start:start + batch]
        n_left = n_used - ((d >= 0) & (d < n_used)).sum(axis=1)
        rx, gone_x, cells_x, xx = gx.rank_without(d, n_left)
        ry, gone_y, cells_y, yy = gy.rank_without(d, n_left)
        if use_table:
            xy = ((rx @ table) * ry).sum(axis=1)
        else:
            xy = ((gx.to_clones.T @ rx.T) * (gy.to_clones.T @ ry.T)).T @ clone_factor[:n_used]
            if within_time:
                xy -= (rx[:, gx.code] * ry[:, gy.code]) @ cell_factor
        # Take away the pairs of the clones that are left out.
        mean_x, mean_y = ((gone * np.where(cells >= 0, g.weight[cells], 0.0)).reshape(len(d), d.shape[1], -1).sum(axis=2)
                          for g, gone, cells in ((gx, gone_x, cells_x), (gy, gone_y, cells_y)))
        xy -= (mean_x * mean_y * clone_factor[d]).sum(axis=1)
        if within_time:
            xy += (gone_x * gone_y * np.where(cells_x >= 0, cell_factor[cells_x], 0.0)).sum(axis=1)
        # A correlation needs variation in both genes, and rho_dag needs two clones. Sums of squares at rounding level count as zero.
        smallest = 1e-12 * n_clones ** 2
        good = (n_left >= (1 if within_time else 2)) & (xx > smallest) & (yy > smallest)
        with np.errstate(divide="ignore", invalid="ignore"):
            result[start:start + len(d)] = np.where(good, xy / np.sqrt(xx * yy), np.nan)
    return result


def _align(values, positions, n):
    """Put the leave-one-out values in the common order of n clones. A clone that was not used leaves the correlation as it is."""
    out = np.full(n, values[0])
    out[positions] = values[1:]
    return out


def _direction_scores(dag, shared, position_dag, position_shared, n):
    """z-score of D in both directions, from the leave-one-out values of rho_dag (one array per direction) and rho_s."""
    out = {}
    shared_loo = _align(shared, position_shared, n)
    for direction in ("xy", "yx"):
        # D with all clones, then without each clone.
        delta = abs(dag[direction][0]) - abs(shared[0])
        leave = np.abs(_align(dag[direction], position_dag, n)) - np.abs(shared_loo)
        se = z = np.nan
        if n >= 2 and np.isfinite(delta) and np.isfinite(leave).all():
            # Jackknife standard error. A spread at rounding level counts as zero.
            se = np.sqrt((n - 1) / n * np.sum((leave - leave.mean()) ** 2)) if np.ptp(leave) > 1e-13 else 0.
            if se > 0:
                z = delta / se
        out[f"sigma_dir_{direction}"] = se
        out[f"z_rho_dag_minus_rho_s_{direction}"] = z
    return out


def cross_jackknife_any_size(early, early_clone, late, late_clone, include_singletons=False):
    """Test the direction of one gene pair, both ways, for clones of any size.

    Parameters
    ----------
    early, late : arrays, cells x 2
        Genes X and Y (columns) in the cells measured at the first and at the second time.
    early_clone, late_clone : arrays
        The clone of each cell. Clones with cells at both times give rho_dag; clones with at least two cells at the second time give rho_s.
    include_singletons : bool
        True: cells that are alone in their clone at the second time also take part in the ranking for rho_s.

    Returns
    -------
    dict
        sigma_dir_xy, sigma_dir_yx                              standard error of D for X to Y and for Y to X
        z_rho_dag_minus_rho_s_xy, z_rho_dag_minus_rho_s_yx      z-score of D; a large positive value supports that direction
        NaN if the correlation is undefined without one of the clones, or if D never changes.
    """
    early, late = np.asarray(early, float), np.asarray(late, float)
    early_clone, late_clone = pd.Index(early_clone), pd.Index(late_clone)
    if early.shape != (len(early_clone), 2) or late.shape != (len(late_clone), 2):
        raise ValueError("early and late must have one row per cell and two columns (the two genes)")
    if early_clone.hasnans or late_clone.hasnans:
        raise ValueError("every cell needs a clone id")
    if not (np.isfinite(early).all() and np.isfinite(late).all()):
        raise ValueError("the expression values contain missing (NaN) or infinite values")
    cross = early_clone.unique().intersection(late_clone.unique(), sort=False)
    sizes = pd.Series(late_clone).value_counts(sort=False)
    twin, single = sizes.index[sizes >= 2], sizes.index[sizes == 1]
    if len(cross) == 0 or len(twin) == 0:
        raise ValueError("the test needs clones with cells at both times and clones with at least two cells at the second time")
    # rho_dag: the cells of the clones that were measured at both times.
    a, b = cross.get_indexer(early_clone), cross.get_indexer(late_clone)
    drop = np.arange(len(cross))[:, None]
    dag = {name: _leave_out(early[a >= 0, i], a[a >= 0], late[b >= 0, j], b[b >= 0], drop, len(cross), len(cross), within_time=False)
           for name, i, j in (("xy", 0, 1), ("yx", 1, 0))}
    # rho_s: the clones with at least two cells at the second time. Single cells come last, because they are only ranked.
    ranked = twin.append(single) if include_singletons else twin
    c = ranked.get_indexer(late_clone)
    shared = _leave_out(late[c >= 0, 0], c[c >= 0], late[c >= 0, 1], c[c >= 0], np.arange(len(ranked))[:, None], len(twin), len(ranked), within_time=True)
    # All clones used in either correlation.
    union = cross.union(ranked, sort=False)
    return _direction_scores(dag, shared, union.get_indexer(cross), union.get_indexer(ranked), len(union))


def _groups(n, partner):
    """The pairs that have to be left out with each clone.

    partner is only used for shuffled controls: pair i then holds the first cell of clone i and the second cell of clone partner[i], so a clone
    appears in two pairs.
    """
    rows = np.arange(n)
    if partner is None:
        return rows[:, None]
    partner = np.asarray(partner)
    if partner.shape != (n,) or not np.array_equal(np.sort(partner), rows):
        raise ValueError("partner must be a permutation of row indices")
    # In a shuffled control, leave out both pairs that contain a cell of the clone.
    return np.column_stack((rows, np.where(partner == rows, -1, np.argsort(partner))))


def corrected_cross_jackknife(cross_ids, early, late, twin_ids, twins, *,
                              include_singletons=False, cross_partner=None, twin_partner=None):
    """Test the direction of one gene pair, both ways, for twin pairs. The same test as `cross_jackknife_any_size`, from arrays of pairs.

    Parameters
    ----------
    cross_ids, early, late : array of M ids, arrays of shape (M, 2)
        Cross-time pairs: the clones, and genes X and Y (columns) in the sister measured first and in the sister measured second.
    twin_ids, twins : array of N ids, array of shape (N, 2, 2)
        Twin pairs at the second time, ordered as clone, sister, gene.
    include_singletons : bool
        True: the late cells of the cross-time pairs also take part in the ranking for rho_s.
    cross_partner, twin_partner : arrays, optional
        Only for shuffled controls: which clone the second cell of each pair came from.

    Returns
    -------
    dict
        sigma_dir_xy, sigma_dir_yx, z_rho_dag_minus_rho_s_xy, z_rho_dag_minus_rho_s_yx, as in `cross_jackknife_any_size`.
    """
    cross, twin = pd.Index(cross_ids), pd.Index(twin_ids)
    m, k = len(cross), len(twin)
    early, late, twins = (np.asarray(v, float) for v in (early, late, twins))
    if early.shape != (m, 2) or late.shape != (m, 2) or twins.shape != (k, 2, 2):
        raise ValueError("Expected two (M, 2) cross arrays and one (N, 2, 2) twin array")
    if any(not ids.is_unique or ids.hasnans for ids in (cross, twin)):
        raise ValueError("Clone IDs must be unique and present within each group")
    if include_singletons and (not cross.intersection(twin).empty or cross_partner is not None):
        raise ValueError("Singletons require disjoint groups and intact cross pairs")
    if not (np.isfinite(early).all() and np.isfinite(late).all() and np.isfinite(twins).all()):
        return {f"{name}_{direction}": np.nan for direction in ("xy", "yx") for name in ("sigma_dir", "z_rho_dag_minus_rho_s")}
    # All clones used in either correlation.
    union = cross.union(twin, sort=False)
    position_cross, position_twin = union.get_indexer(cross), union.get_indexer(twin)
    pairs = np.arange(m)
    cross_drop, twin_drop = _groups(m, cross_partner), _groups(k, twin_partner)
    dag = {name: _leave_out(early[:, i], pairs, late[:, j], pairs, cross_drop, m, m, within_time=False) for name, i, j in (("xy", 0, 1), ("yx", 1, 0))}
    cells, pair_of_cell, n_ranked = twins.reshape(2 * k, 2), np.repeat(np.arange(k), 2), k
    # Late cells of the cross-time pairs, added to the ranking only.
    if include_singletons:
        cells, pair_of_cell, n_ranked = np.vstack((cells, late)), np.append(pair_of_cell, k + pairs), k + m
        extra = np.full((m, twin_drop.shape[1]), -1)
        extra[:, 0] = k + pairs
        twin_drop, position_twin = np.vstack((twin_drop, extra)), np.append(position_twin, position_cross)
    shared = _leave_out(cells[:, 0], pair_of_cell, cells[:, 1], pair_of_cell, twin_drop, k, n_ranked, within_time=True)
    return _direction_scores(dag, shared, position_cross, position_twin, len(union))


def benchmark_direction_scores(early, late, twins, stats, pairs, cross_ids, twin_ids):
    """Direction scores of the gene pairs of a benchmark network.

    early, late: cells x genes, for the cross-time pairs; expression or its ranks give the same result. twins: clones x 2 x genes at the second
    time. stats: results of `twin_stats` for each pair. pairs: the two gene columns of each pair.
    Returns one list per score, in the order of `pairs`; _12 is the first gene to the second, _21 the reverse.
    """
    # Exact standard deviation of rho_dag when the cross-time pairs are shuffled.
    sd = 1 / np.sqrt(len(cross_ids) - 1)
    columns = []
    for (a, b), observed in zip(pairs, stats):
        take = [a, b]
        result = corrected_cross_jackknife(cross_ids, early[:, take], late[:, take],
                                           twin_ids, twins[:, :, take])
        row = dict(sigma_cross_12=sd, sigma_cross_21=sd, sigma_rho_s=observed.get("sigma_rho_s", np.nan))
        for key in ("sigma_dir", "z_rho_dag_minus_rho_s"):
            row[key + "_12"] = result[key + "_xy"]
            row[key + "_21"] = result[key + "_yx"]
        columns.append(row)
    return pd.DataFrame(columns).to_dict(orient="list")


# --------------------------------------------------------------------------------------------------
# Bootstrap: rho_s without a shared state
# --------------------------------------------------------------------------------------------------
def _scores(codes, weights):
    """Ranks of the weighted twin pairs, with mean 0 and variance 1. codes: the values as whole numbers 0, 1, ...; weights: one per pair."""
    # Each sister carries half the weight of its pair. Equal values form a group and get its middle rank.
    mass = np.bincount(codes.ravel(), weights=np.repeat(weights, 2))
    if np.count_nonzero(mass) < 2:
        raise ValueError("Cannot rank a constant gene in the weighted sample.")
    mass /= mass.sum()
    centered = np.cumsum(mass) - 0.5 * mass - 0.5
    return (centered / np.sqrt(mass @ (centered ** 2)))[codes]


def _products(rx, ry):
    """What each twin pair adds to rho_s, rho, h_x and h_y (the four columns)."""
    a, b = rx.T
    c, d = ry.T
    # rho_s: X and Y in different sisters; rho: in the same sister; h: one gene in both sisters.
    return np.column_stack(((a*d + b*c)/2, (a*c + b*d)/2, a*b, c*d))


def _search_fraction(fit_at, rho):
    """Find the largest fraction f of the co-expression that can be kept while rho_s is 0. Returns f and the fit.

    fit_at(f) returns a fit, or None if it fails. A strong co-expression cannot always be kept without a shared state.
    """
    # Try to keep all of the co-expression first.
    best = fit_at(1.)
    if best is not None:
        return 1., best

    # Otherwise halve the range again and again. f stays between 0 and 1, so the sign of rho cannot change.
    lo, hi = 0., 1.
    if rho != 0.:
        for _ in range(BISECTION_STEPS):
            mid = (lo + hi) / 2
            candidate = fit_at(mid)
            if candidate is None:
                hi = mid
            else:
                lo, best = mid, candidate
        if best is None:
            best = fit_at(0.)
    if best is None:
        raise ValueError("Shared null fit failed on observed pairs at every tested fraction "
                         f"(maximum allowed constraint error {FIT_TOL:g}).")
    return lo, best


def _twice_centered_midranks(codes):
    """Centred ranks times two, as whole numbers and so without rounding."""
    counts = np.bincount(codes.ravel())
    return (2 * counts.cumsum() - counts - codes.size)[codes]


def _fit(terms_of, n, rho_is_zero=False):
    """Weight the n clones so that rho_s is 0 and rho, h_x and h_y stay as measured.

    terms_of(weights) returns what each clone adds to rho_s, rho, h_x and h_y.
    Returns the weights and a dictionary with the measured values, the fraction of rho that was kept, and how good the fit is.
    """
    terms = terms_of(np.ones(n))
    rho_s, rho, hx, hy = terms.mean(axis=0)
    if rho_is_zero:
        rho = 0.

    # The weights are an exponential function of these four values, so they are always positive.
    features = (terms - terms.mean(axis=0)) / np.maximum(terms.std(axis=0), 1e-9)

    def evaluate(theta):
        """Weights for one trial, and the four correlations they give."""
        # The ranks depend on the weights, so they are computed again at every step.
        p = softmax(features @ theta)
        moments = p @ terms_of(p)
        return p, moments

    def fit_at(f):
        """Fit the weights while keeping the fraction f of rho. Returns None if the fit fails."""
        # Targets for rho_s, rho, h_x and h_y.
        goal = np.array([0., f * rho, hx, hy])
        fit = least_squares(lambda t: evaluate(t)[1] - goal, np.zeros(4), max_nfev=250,
                            gtol=1e-13, ftol=1e-13, xtol=1e-13)
        p, moments = evaluate(fit.x)
        error = np.max(np.abs(moments - goal))
        if np.isfinite(error) and error <= FIT_TOL:
            return p, float(error)
        return None

    fraction, (p, error) = _search_fraction(fit_at, rho)
    info = dict(rho_observed=float(rho), rho_s_observed=float(rho_s),
                rho_fraction=fraction, rho_0=float(fraction * rho),
                h_x=float(hx), h_y=float(hy), constraint_error=error,
                weight_ess=float(1 / (p @ p)), max_pair_probability=float(p.max()))
    return p, info


def bootstrap_rho_s(x, y, n_draws=10_000, seed=0, *, return_info=False):
    """Draw rho_s many times as if the two genes shared no state.

    Parameters
    ----------
    x, y : arrays of shape (N, 2)
        Expression of the two genes. Each row is a twin pair, each column a sister.
    n_draws : int
        Number of random draws of N pairs.
    seed : int
        Makes the draws repeatable.
    return_info : bool
        True: also return a dictionary with the measured correlations, the fraction of rho kept (rho_fraction), the quality of the fit and
        the numerical z-score (z_rho_s_numerical).

    Returns
    -------
    (draws of rho_s, weight of each pair, largest error of the fit), plus the dictionary with return_info=True.

    Raises ValueError if the weights cannot be found or a draw contains only one value of a gene; this can happen for rarely expressed genes.
    A warning is given if only part of rho could be kept (not with return_info=True, where rho_fraction shows it).
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape != y.shape or len(x) < 2:
        raise ValueError("Expected matching (N, 2) arrays with at least two twin pairs.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expression values must be finite.")
    if not isinstance(n_draws, (int, np.integer)) or n_draws < 2:
        raise ValueError("At least two bootstrap draws are required.")

    # Only the order of the values matters; whole numbers make ranking fast.
    x, y = (np.unique(g, return_inverse=True)[1].reshape(g.shape) for g in (x, y))
    # Whole-number ranks show whether rho is exactly 0; rounding could give it a sign otherwise.
    rho_is_zero = np.sum(_twice_centered_midranks(x) * _twice_centered_midranks(y)) == 0
    p, info = _fit(lambda weights: _products(_scores(x, weights), _scores(y, weights)), len(x), rho_is_zero)
    if info["rho_fraction"] < 1 and not return_info:
        warnings.warn(f"Shared null retained f={info['rho_fraction']:g} of observed rho "
                      f"(rho_0={info['rho_0']:.6g}). Use return_info=True for diagnostics.",
                      RuntimeWarning, stacklevel=2)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    # Each draw takes N pairs with these weights, ranks them again and computes rho_s.
    for i in range(n_draws):
        counts = rng.multinomial(len(p), p)
        try:
            rx, ry = _scores(x, counts), _scores(y, counts)
        except ValueError as exc:
            raise ValueError(f"Undefined rho_s in bootstrap draw {i}: {exc}") from exc
        draws[i] = counts @ (rx[:, 0]*ry[:, 1] + rx[:, 1]*ry[:, 0]) / (2*len(p))
    sd = draws.std(ddof=1)
    if sd == 0:
        raise ValueError("No variation in bootstrap rho_s, cannot standardize.")
    result = (draws, p, info["constraint_error"])
    if return_info:
        info["z_rho_s_numerical"] = float(np.sign(info["rho_observed"]) *
                                          (info["rho_s_observed"] - draws.mean()) / sd)
        return (*result, info)
    return result
