"""Helpers shared by the benchmark figures (synthetic and real networks): top-k edge selection and F1 of a network.

A network is a set of ordered gene pairs ``(source, target)``; scores are pandas Series indexed by such pairs.
"""
# %% Imports
import numpy as np

from paper_analysis.benchmarks.analysis_code.tied_scores import tie_equal_scores


# %% Functions
def top_k(scores, k):
    """Pairs whose score is at least the k-th highest score (ties with the k-th are kept, so more than k pairs can be returned).

    Parameters
    ----------
    scores : pandas.Series
        Score per pair (index = the pair). NaN is never selected.
    k : int
        Number of pairs wanted, normally the number of true edges.

    Returns
    -------
    set
        The selected index values (pairs).
    """
    s = scores.dropna().astype(float)
    s[:] = tie_equal_scores(s)
    s = s.sort_values(ascending=False)
    return set(s.index[s >= s.iloc[k - 1]])


def f1_of(chosen, truth, k):
    """F1 of a chosen edge set against the true edges.

    Parameters
    ----------
    chosen : collection
        Edges selected by a method.
    truth : collection
        True edges.
    k : int
        Number of true edges (the recall denominator).

    Returns
    -------
    float
        ``2 p r / (p + r)`` with precision ``p = TP / len(chosen)`` and recall ``r = TP / k``; 0.0 if both are 0.
    """
    tp = sum(1 for e in chosen if e in truth)
    p, r = (tp / len(chosen) if chosen else 0.0), tp / k
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def radar_select(scores, n, k, nonneg):
    """The top-k rule of ``compute_metrics.score_directed`` (the radar top-k F1) on one replicate.

    Every ordered pair of the ``n`` genes is a candidate. A pair that is unscored or NaN gets 0 with ``nonneg`` and
    the lowest score minus 1 for TwINFER. Every pair scoring at least the k-th score is selected (ties kept); with ``nonneg`` a zero
    score is never selected.

    Parameters
    ----------
    scores : pandas.Series
        Score per pair, indexed by (source, target) (repeated pairs: the maximum is used).
    n : int
        Number of genes (pairs are ``(a, b)`` with ``a != b``, both in ``range(n)``).
    k : int
        Number of true directed edges.
    nonneg : bool
        True for the other methods (scores >= 0, zero means "no edge"), False for TwINFER.

    Returns
    -------
    set
        The selected ordered pairs.
    """
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    lookup = scores.groupby(level=[0, 1]).max().to_dict()
    values = [v for v in lookup.values() if np.isfinite(v)]
    floor = 0.0 if nonneg else (min(values) - 1.0 if values else -1.0)
    s = np.array([lookup.get(p, floor) for p in pairs], float)
    s = tie_equal_scores(np.where(np.isnan(s), floor, s))
    kth = np.sort(s)[::-1][min(k, len(s)) - 1]
    threshold = max(s[s > 0].min() if (s > 0).any() else np.inf, kth) if nonneg else kth
    return {p for p, v in zip(pairs, s) if v >= threshold}
