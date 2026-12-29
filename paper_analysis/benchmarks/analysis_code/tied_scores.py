"""Exact ties between scores that differ only by floating-point rounding, shared by all benchmark scoring and figures.

A symmetric method gives X -> Y and Y -> X the same score, but the two stored numbers can differ in their last digits. Without
correction such a pair would be ranked in a random order.
"""
# %% Imports
import numpy as np

# %% Settings
RELATIVE_TOLERANCE = 1e-10    # rounding differences are below 1e-12, different scores of a method are further apart than 1e-9


# %% Functions
def tie_equal_scores(scores):
    """Give scores that are equal up to rounding exactly the same value.

    Input     scores: sequence of numbers; NaN and infinite values are left as they are
    Output    numpy array in the same order; neighbours (in sorted order) closer than RELATIVE_TOLERANCE get the smallest value of their group
    Example   tie_equal_scores([0.3, 0.1 + 0.2, 0.5])    ->    [0.3, 0.3, 0.5]
    """
    scores = np.array(scores, float)
    finite = np.flatnonzero(np.isfinite(scores))
    if len(finite) == 0:
        return scores
    order = finite[np.argsort(scores[finite], kind="stable")]
    values = scores[order]
    size = np.maximum(np.abs(values[1:]), np.abs(values[:-1]))
    starts = np.concatenate([[True], np.diff(values) > RELATIVE_TOLERANCE * size])
    scores[order] = values[starts][np.cumsum(starts) - 1]
    return scores
