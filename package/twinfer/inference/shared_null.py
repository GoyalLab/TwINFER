"""Constrained bootstrap of the twin-shared Spearman correlation (two cells per clone)."""

import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

FIT_TOL = 1e-8
BISECTION_STEPS = 8


def _scores(codes, weights):
    """Pooled, standardized midranks. Each sister has half its pair's normalized mass."""
    # Precomputed tie groups avoid sorting the same observations in each replicate.
    mass = np.bincount(codes.ravel(), weights=np.repeat(weights, 2))
    if np.count_nonzero(mass) < 2:
        raise ValueError("Cannot rank a constant gene in the weighted sample.")
    mass /= mass.sum()
    centered = np.cumsum(mass) - 0.5 * mass - 0.5
    return (centered / np.sqrt(mass @ (centered ** 2)))[codes]


def _products(rx, ry):
    """Pair contributions to rho_s, rho, h_x and h_y, in that order."""
    a, b = rx.T
    c, d = ry.T
    return np.column_stack(((a*d + b*c)/2, (a*c + b*d)/2, a*b, c*d))


def _search_fraction(fit_at, rho):
    """Keep the highest passing fraction visited. A failed fit need not prove infeasibility."""
    best = fit_at(1.)
    if best is not None:
        return 1., best

    # Each trial starts from the same initialization. Search on f, including
    # for negative rho, so that the sign of co-expression cannot be reversed.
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
            best = fit_at(0.)  # Never assume the zero endpoint is feasible.
    if best is None:
        raise ValueError("Shared null fit failed on observed pairs at every tested fraction "
                         f"(maximum allowed constraint error {FIT_TOL:g}).")
    return lo, best


def _twice_centered_midranks(codes):
    """Integer midranks times two, centered across both sisters."""
    counts = np.bincount(codes.ravel())
    return (2 * counts.cumsum() - counts - codes.size)[codes]


def _fit(x, y):
    n = len(x)
    uniform = np.ones(n)
    terms = _products(_scores(x, uniform), _scores(y, uniform))
    rho_s, rho, hx, hy = terms.mean(axis=0)
    # Standardization can turn an exactly zero rank product into roundoff.
    # Preserve sign(0) in S9 without rounding away small nonzero correlations.
    if np.sum(_twice_centered_midranks(x) * _twice_centered_midranks(y)) == 0:
        rho = 0.

    # Exponential tilting uses fixed features, but the four constraints concern
    # the ranks *under the fitted distribution*. Recompute those on every step.
    features = (terms - terms.mean(axis=0)) / np.maximum(terms.std(axis=0), 1e-9)

    def evaluate(theta):
        p = softmax(features @ theta)
        moments = p @ _products(_scores(x, p), _scores(y, p))
        return p, moments

    def fit_at(f):
        goal = np.array([0., f * rho, hx, hy])
        fit = least_squares(lambda t: evaluate(t)[1] - goal, np.zeros(4), max_nfev=250,
                            gtol=1e-13, ftol=1e-13, xtol=1e-13)
        p, moments = evaluate(fit.x)
        error = np.max(np.abs(moments - goal))
        if np.isfinite(error) and error <= FIT_TOL:
            return p, float(error)
        return None

    # Eq. E9 bounds |rho_0| by sqrt((1-hx)*(1-hy)) at zero shared
    # correlation. The observed support can be more restrictive. Find f
    # from the fits, without using the bound to clip rho or seed the search.
    fraction, (p, error) = _search_fraction(fit_at, rho)
    info = dict(rho_observed=float(rho), rho_s_observed=float(rho_s),
                rho_fraction=fraction, rho_0=float(fraction * rho),
                h_x=float(hx), h_y=float(hy), constraint_error=error,
                weight_ess=float(1 / (p @ p)), max_pair_probability=float(p.max()))
    return p, info


def bootstrap_rho_s(x, y, n_draws=10_000, seed=0, *, return_info=False):
    """Estimate the null of rho_s from aligned raw expression arrays of shape (N, 2).

    Return (draws, pair probabilities, maximum absolute constraint error).
    With return_info=True, append a dictionary with the observed and targeted
    co-expression, retained fraction, raw sister correlations, fit diagnostics
    and the signed numerical z-score (using the observed sign and sample SD).
    The constraints apply to the fitted distribution. Individual draws fluctuate.
    Each replicate samples N intact pairs with replacement and re-ranks both
    genes. The fitted distribution targets (0, f*rho, h_x, h_y). Try f=1 first.
    If that fit fails, use eight bisection steps in [0,1] with tolerance 1e-8
    on each correlation. Raise ValueError if no tested fit passes or a draw
    has undefined correlations. Never substitute a permutation for a failed fit.
    This is a fitted bootstrap, not an exact randomization test.
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape != y.shape or len(x) < 2:
        raise ValueError("Expected matching (N, 2) arrays with at least two twin pairs.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expression values must be finite.")
    if not isinstance(n_draws, (int, np.integer)) or n_draws < 2:
        raise ValueError("At least two bootstrap draws are required.")

    x, y = (np.unique(g, return_inverse=True)[1].reshape(g.shape) for g in (x, y))
    p, info = _fit(x, y)
    if info["rho_fraction"] < 1 and not return_info:
        warnings.warn(f"Shared null retained f={info['rho_fraction']:g} of observed rho "
                      f"(rho_0={info['rho_0']:.6g}). Use return_info=True for diagnostics.",
                      RuntimeWarning, stacklevel=2)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for i in range(n_draws):
        # Multiplicities are equivalent to expanding the resampled rows, including ties.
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
