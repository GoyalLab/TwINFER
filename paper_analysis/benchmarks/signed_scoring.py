"""Signed scoring of inferred networks (shared by the real_network and synthetic_network analyses).

Every item (an unordered gene pair for the undirected scoring, an ordered pair X -> Y for the directed scoring) has two POSITIONS, activation (+1) and repression (-1).
A true edge makes the position of its true sign true (an unordered pair with opposite signs in its two directions has both positions true). A method gives every item a score and a sign:
its score goes to the position of its own sign, the other position of the item gets a floor value below every score (so an edge with the wrong sign counts as a false positive for its position and
leaves the true position unscored).
  signed AUPRC x base rate : area under the precision-recall curve over all positions / (true positions / all positions);  1.0 = chance
  signed top-k F1          : the k highest-scoring items (k = number of true items; items tied with the k-th score are kept) as (item, sign) positions; precision, recall, F1 against the true positions
Methods whose weights are all positive (PIDC, GENIE3, GRNBoost2, SCODE) take the sign of the Spearman correlation of the pair (SPEARMAN baseline, compute_spearman_baseline.py).
"""
from itertools import combinations, permutations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve


def score_signed(scored, genes, true_positions, directed, nonneg):
    """scored: {item: (score, sign)} with item = (a, b) ordered (directed) or frozenset({a, b}) (undirected), sign +1 / -1;  true_positions: set of (item, sign).
    nonneg=True: scores are >= 0 and unscored items get 0 (BEELINE-style, zero scores are never selected); False: scores can be negative, unscored items rank last."""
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
    return dict(auprc=auprc, base_rate=base, auprc_x=auprc / base, topk_precision=p, topk_recall=r, topk_f1=(2 * p * r / (p + r) if p + r > 0 else 0.0), k=k, n_selected=len(selected))


# def beeline_items(ranked, directed):
#     """BEELINE rankedEdges (Gene1, Gene2, EdgeWeight) -> {item: (|weight|, sign)}: for the undirected scoring the stronger of the two directions of a pair; sign of the weight (0 -> +1)."""
#     ranked = ranked[ranked.Gene1 != ranked.Gene2]
#     weight = ranked.EdgeWeight.fillna(0.0).to_numpy(float)
#     out = {}
#     for a, b, w in zip(ranked.Gene1, ranked.Gene2, weight):
#         item = (a, b) if directed else frozenset((a, b))
#         if item not in out or abs(w) > out[item][0]:
#             out[item] = (abs(w), 1 if w >= 0 else -1)
#     return out
# [2026-11-12: replaced by the version with signs= below]
def beeline_items(ranked, directed, signs=None):
    """BEELINE rankedEdges (Gene1, Gene2, EdgeWeight) -> {item: (|weight|, sign)}: for the undirected scoring the stronger of the two directions of a pair; sign of the weight (0 -> +1).
    signs: {item: +1/-1} (see spearman_signs) for the methods whose weights are all positive (GENIE3, GRNBoost2, PIDC, SCODE): the sign of an item is then the sign of the Spearman correlation of its two genes."""
    ranked = ranked[ranked.Gene1 != ranked.Gene2]
    weight = ranked.EdgeWeight.fillna(0.0).to_numpy(float)
    out = {}
    for a, b, w in zip(ranked.Gene1, ranked.Gene2, weight):
        item = (a, b) if directed else frozenset((a, b))
        if item not in out or abs(w) > out[item][0]:
            sign = (signs.get(item, 1) if signs is not None else (1 if w >= 0 else -1))
            out[item] = (abs(w), sign)
    return out


SIGNLESS = ("GENIE3", "GRNBOOST2", "PIDC", "SCODE")      # methods whose weights are all positive: they take the sign of the Spearman correlation (2026-11-12; before: activation everywhere)


def spearman_signs(spearman_ranked, directed):
    """{item: +1/-1} from the rankedEdges.csv of the SPEARMAN baseline (signed rho of every ordered pair; rho = 0 -> +1)."""
    s = spearman_ranked[spearman_ranked.Gene1 != spearman_ranked.Gene2]
    return {((a, b) if directed else frozenset((a, b))): (1 if w >= 0 else -1) for a, b, w in zip(s.Gene1, s.Gene2, s.EdgeWeight.fillna(0.0))}
