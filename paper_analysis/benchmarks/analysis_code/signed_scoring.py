"""Signed scoring of inferred networks, shared by the synthetic and the real networks.

Every item (an unordered gene pair, or an ordered pair X -> Y for directed scoring) has two positions: activation (+1) and
repression (-1). A true edge makes the position of its sign true. A method's score goes to the position of the sign it inferred;
the other position gets a floor value. An edge with the wrong sign is therefore a false positive and leaves the true position
unscored.
  signed AUPRC x base rate   area under the precision-recall curve over all positions / share of true positions (1.0 = random)
  signed top-k F1            F1 of the k highest-scoring items, k = number of true items; items tied with the k-th are kept
Scores that differ only by floating-point rounding count as tied (tied_scores.py).
GENIE3, GRNBoost2, PIDC and SCODE are used without a sign of their own; they take the sign of the Spearman correlation of the two genes.
"""
# %% Imports
from itertools import combinations, permutations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve

from paper_analysis.benchmarks.analysis_code.tied_scores import tie_equal_scores


# %% Functions
def score_signed(scored, genes, true_positions, directed, nonneg):
    """Signed AUPRC and top-k metrics of one method.

    scored: {item: (score, sign)}, item = (a, b) if directed, else frozenset({a, b}); true_positions: set of (item, sign).
    nonneg=True: scores are >= 0, unscored items get 0 and zeros are never selected.
    nonneg=False: scores can be negative and unscored items rank last."""
    tied = tie_equal_scores([value for value, _ in scored.values()])
    scored = {item: (value, sign) for value, (item, (_, sign)) in zip(tied, scored.items())}
    items = list(permutations(genes, 2)) if directed else [frozenset(p) for p in combinations(genes, 2)]
    values = [scored[i][0] for i in items if i in scored and np.isfinite(scored[i][0])]
    floor = 0.0 if nonneg else (min(values) - 1.0 if values else -1.0)
    positions = [(i, s) for i in items for s in (1, -1)]
    labels = np.array([(i, s) in true_positions for i, s in positions], int)
    scores = np.array([scored[i][0] if (i in scored and np.isfinite(scored[i][0]) and scored[i][1] == s) else floor for i, s in positions], float)
    base = labels.mean()
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(auc(recall, precision))
    true_items = {i for i, _ in true_positions}
    k = len(true_items)
    ranked = sorted((i for i in items if i in scored and np.isfinite(scored[i][0])), key=lambda i: -scored[i][0])
    selected = set()
    if ranked:
        kth = scored[ranked[min(k, len(ranked)) - 1]][0]
        threshold = max(min((scored[i][0] for i in ranked if scored[i][0] > 0), default=np.inf), kth) if nonneg else kth
        selected = {(i, scored[i][1]) for i in ranked if scored[i][0] >= threshold}
    tp = len(selected & true_positions)
    p = tp / len(selected) if selected else 0.0
    r = tp / len(true_positions)
    return dict(
        auprc=auprc,
        base_rate=base,
        auprc_x=auprc / base,
        topk_precision=p,
        topk_recall=r,
        topk_f1=(2 * p * r / (p + r) if p + r > 0 else 0.0),
        k=k,
        n_selected=len(selected),
    )


def beeline_items(ranked, directed, signs=None):
    """Ranked edges (Gene1, Gene2, EdgeWeight) as {item: (|weight|, sign)}; undirected: the stronger direction of each pair.

    signs: {item: +1 or -1} from spearman_signs, for the methods in SIGNLESS; otherwise the sign of the weight is used."""
    ranked = ranked[ranked.Gene1 != ranked.Gene2]
    weight = ranked.EdgeWeight.fillna(0.0).to_numpy(float)
    out = {}
    for a, b, w in zip(ranked.Gene1, ranked.Gene2, weight):
        item = (a, b) if directed else frozenset((a, b))
        if item not in out or abs(w) > out[item][0]:
            sign = (signs.get(item, 1) if signs is not None else (1 if w >= 0 else -1))
            out[item] = (abs(w), sign)
    return out


SIGNLESS = ("GENIE3", "GENIE3_JITTER", "GRNBOOST2", "PIDC", "SCODE")    # these take the sign of the Spearman correlation


def spearman_signs(spearman_ranked, directed):
    """{item: +1 or -1}: sign of the Spearman correlation, from the rankedEdges.csv of the co-expression baseline."""
    s = spearman_ranked[spearman_ranked.Gene1 != spearman_ranked.Gene2]
    return {((a, b) if directed else frozenset((a, b))): (1 if w >= 0 else -1) for a, b, w in zip(s.Gene1, s.Gene2, s.EdgeWeight.fillna(0.0))}
