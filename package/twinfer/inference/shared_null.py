"""Constrained bootstrap of the twin-shared Spearman correlation (two cells per clone)."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax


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


def _fit(x, y):
    n = len(x)
    uniform = np.ones(n)
    terms = _products(_scores(x, uniform), _scores(y, uniform))
    target = terms.mean(axis=0)
    target[0] = 0.
    _, rho, hx, hy = target
    # The covariance matrices of the sister sums and differences must both be PSD.
    if rho**2 > min((1-hx)*(1-hy), (1+hx)*(1+hy)) + 1e-10:
        raise ValueError("Infeasible shared null: rho, h_x and h_y violate the covariance bound at rho_s=0.")

    # Exponential tilting uses fixed features, but the four constraints concern
    # the ranks *under the fitted distribution*. Recompute those on every step.
    features = (terms - terms.mean(axis=0)) / np.maximum(terms.std(axis=0), 1e-9)

    def evaluate(theta):
        p = softmax(features @ theta)
        moments = p @ _products(_scores(x, p), _scores(y, p))
        return p, moments - target

    fit = least_squares(lambda t: evaluate(t)[1], np.zeros(4), max_nfev=250,
                        gtol=1e-13, ftol=1e-13, xtol=1e-13)
    probabilities, residual = evaluate(fit.x)
    error = np.max(np.abs(residual))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError(f"Shared null fit failed on observed pairs (max constraint error {error:.3g}).")
    return probabilities, float(error)


def bootstrap_rho_s(x, y, n_draws=10_000, seed=0):
    """Estimate the null of rho_s from aligned raw expression arrays of shape (N, 2).

    Return (draws, pair probabilities, maximum absolute constraint error).
    Each replicate samples N intact pairs with replacement and re-ranks both
    genes. The fitted distribution targets (0, rho, h_x, h_y), not each draw.
    The constraints need not be feasible on the observed support. Raise
    ValueError on failure or undefined correlations, without switching nulls.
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
    p, error = _fit(x, y)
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
    if draws.std(ddof=1) == 0:
        raise ValueError("No variation in bootstrap rho_s, cannot standardize.")
    return draws, p, error
