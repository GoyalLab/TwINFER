"""Delete-one-clone standard errors for the corrected cross-time correlation (S13)."""

import numpy as np
import pandas as pd


def _rank_deletions(x, y, groups, active):
    """Full Spearman correlation and correlations with each group of rows removed.

    Rows before 'active' contribute to the correlation. Optional trailing cells
    only affect the rank pool (a singleton has twice the mass of a twin cell).
    Each row of groups gives indices to drop together, padded with -1.
    """
    fail = np.full(len(groups) + 1, np.nan)
    if active < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return fail
    weights = np.ones(len(x))
    weights[active:] = 2.
    ix, iy = (np.unique(v, return_inverse=True)[1].ravel() for v in (x, y))
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    # A small contingency table makes tied count data cheap. For continuous
    # measurements use row products in bounded batches, without a dense grid.
    use_table = nx * ny <= max(256, 4 * active)
    if use_table:
        grid = np.bincount(ix[:active] * ny + iy[:active], minlength=nx * ny).reshape(nx, ny).astype(float)
    batch = max(1, 250_000 // max(nx, ny, 1 if use_table else active))
    drops = np.vstack((np.full((1, groups.shape[1]), -1, int), groups))
    result = np.empty(len(drops))
    masses = [np.bincount(i, weights=weights) for i in (ix, iy)]
    counts = [np.bincount(i[:active], minlength=len(w)).astype(float) for i, w in zip((ix, iy), masses)]

    for start in range(0, len(drops), batch):
        d = drops[start:start + batch]
        rows = np.arange(len(d))[:, None]
        removed = (d >= 0) & (d < active)
        n = active - removed.sum(axis=1)
        # Rebuild midranks from the updated marginal counts, including ties.
        def rerank(code, mass, count):
            bins = np.broadcast_to(mass, (len(d), len(mass))).copy()
            np.add.at(bins, (rows, code[d]), -weights[d] * (d >= 0))
            r = np.cumsum(bins, axis=1) - 0.5 * bins
            total = np.einsum("ij,j->i", r, count) - (r[rows, code[d]] * removed).sum(1)
            r -= (total / np.maximum(n, 1))[:, None]
            gone = r[rows, code[d]] * removed
            ss = np.einsum("ij,ij,j->i", r, r, count) - (gone**2).sum(1)
            return r, gone, ss

        a, ax, xx = rerank(ix, masses[0], counts[0])
        b, by, yy = rerank(iy, masses[1], counts[1])
        if use_table:
            xy = np.einsum("ij,jk,ik->i", a, grid, b)
        else:
            xy = np.einsum("ij,ij->i", a[:, ix[:active]], b[:, iy[:active]])
        xy -= (ax * by).sum(1)
        good = (n >= 2) & (xx > 0) & (yy > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result[start:start + len(d)] = np.where(good, xy / np.sqrt(xx * yy), np.nan)
    return result


def _groups(n, partner):
    """Row(s) involving each source clone, including both endpoints in a shuffled control."""
    rows = np.arange(n)
    if partner is None:
        return rows[:, None]
    partner = np.asarray(partner)
    if partner.shape != (n,) or not np.array_equal(np.sort(partner), rows):
        raise ValueError("partner must be a permutation of row indices")
    return np.column_stack((rows, np.where(partner == rows, -1, np.argsort(partner))))


def _align(values, positions, n):
    """A clone absent from this estimate leaves the full estimate unchanged."""
    out = np.full(n, values[0])
    out[positions] = values[1:]
    return out


def corrected_cross_jackknife(cross_ids, early, late, twin_ids, twins, *,
                              include_singletons=False, cross_partner=None, twin_partner=None):
    """Compute the S13 standard error and z-score for both directions.

    early and late have shape (M, 2) with columns X,Y. twins has shape
    (N, 2, 2), indexed by clone, sister, gene at the later time. Each ID
    appears once per group. Delete an overlapping ID jointly. Cross-only
    cells enter the shared rank pool only if include_singletons is true.
    Optional partner permutations describe *already paired* random controls.

    Return a dict with sigma_dir_{xy,yx} and z_rho_dag_minus_rho_s_{xy,yx}.
    Undefined deletions invalidate that direction. A zero SE gives a NaN z.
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
    union = cross.union(twin, sort=False)
    n = len(union)
    ic, it = union.get_indexer(cross), union.get_indexer(twin)
    cross_drop = _groups(m, cross_partner)
    # Swap the two late Y values to express the shared statistic as one
    # correlation over both orientations of each pair. Delete both rows.
    paired = _groups(k, twin_partner)
    twin_drop = np.column_stack((2 * paired, 2 * paired + 1))
    twin_drop[twin_drop < 0] = -1
    x, y = twins[:, :, 0].ravel(), twins[:, ::-1, 1].ravel()
    if include_singletons:
        x, y = np.r_[x, late[:, 0]], np.r_[y, late[:, 1]]
        extra = np.full((m, twin_drop.shape[1]), -1, int)
        extra[:, 0] = 2 * k + np.arange(m)
        twin_drop = np.vstack((twin_drop, extra))
        it = np.r_[it, ic]
    shared = _rank_deletions(x, y, twin_drop, 2 * k)
    shared_loo = _align(shared, it, n)
    out = {}
    for direction, i, j in (("xy", 0, 1), ("yx", 1, 0)):
        dag = _rank_deletions(early[:, i], late[:, j], cross_drop, m)
        delta = abs(dag[0]) - abs(shared[0])
        leave = np.abs(_align(dag, ic, n)) - np.abs(shared_loo)
        se = z = np.nan
        if n >= 2 and np.isfinite(delta) and np.isfinite(leave).all():
            se = np.sqrt((n - 1) / n * np.sum((leave - leave.mean()) ** 2))
            if np.ptp(leave) <= 16 * np.finfo(float).eps:
                se = 0.
            if se > 0:
                z = delta / se
        out[f"sigma_dir_{direction}"] = se
        out[f"z_rho_dag_minus_rho_s_{direction}"] = z
    return out


def benchmark_direction_scores(early, late, twins, stats, pairs, cross_ids, twin_ids):
    """Apply S13 to the preselected benchmark pairs. Ranks preserve order and ties."""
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
