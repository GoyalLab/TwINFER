"""Signed scoring helpers: rank by the score AS GIVEN (higher = more likely an edge), no absolute value. For scores that can be negative (e.g. |rho_cross| - |rho_s|, gated versions).
score_mixed_network_sweep.compute_auprc / dedupe_predictions / top_k_tie_aware_selection and score_undirected_comparison.score all rank by |EdgeWeight|, which turns negative scores into large positive ones;
on non-negative scores these helpers give identical numbers (checked against the |.| versions on |rho_cross| alone).
directed(r, gt): all n(n-1) ordered pairs (self-loops excluded, missing = lowest), AUPRC (sklearn precision_recall_curve + auc, as M.compute_auprc), top-k tie-aware F1 with k = true directed edges.
undirected(r, gt): each unordered pair takes the larger of its two directed scores; AUPRC over all n(n-1)/2 pairs; top-k tie-aware with k = true undirected edges.
Both return dict(auprc, auprc_x, f1) with auprc_x = AUPRC / base rate (true edges / possible pairs).
"""
from itertools import combinations, permutations
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

def _score(labels, scores, k):
    scores = np.asarray(scores, float); labels = np.asarray(labels, int)
    p, r, _ = precision_recall_curve(labels, scores); au = float(auc(r, p))
    order = np.sort(scores)[::-1]; kth = order[min(k, len(order)) - 1]; sel = scores >= kth   # tie-aware: keep everything tied with the k-th score
    tp = int((labels[sel]).sum()); prec = tp / sel.sum(); rec = tp / labels.sum(); f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return au, f1

def directed(r, gt):
    gt = gt[gt.Gene1 != gt.Gene2]; genes = sorted(set(gt.Gene1) | set(gt.Gene2)); true = set(zip(gt.Gene1, gt.Gene2)); pairs = list(permutations(genes, 2))
    lk = dict(zip(zip(r.Gene1, r.Gene2), r.EdgeWeight)); low = np.nanmin(r.EdgeWeight) - 1.0 if len(r) else -1.0
    s = [lk.get(e, low) if np.isfinite(lk.get(e, low)) else low for e in pairs]; lab = [e in true for e in pairs]; au, f1 = _score(lab, s, len(true))
    return dict(auprc=au, auprc_x=au / (len(true) / len(pairs)), f1=f1)

def undirected(r, gt):
    gt = gt[gt.Gene1 != gt.Gene2]; genes = sorted(set(gt.Gene1) | set(gt.Gene2)); true = {frozenset(x) for x in zip(gt.Gene1, gt.Gene2)}; pairs = [frozenset(p) for p in combinations(genes, 2)]
    best = {}
    for a, b, w in zip(r.Gene1, r.Gene2, r.EdgeWeight):
        if a == b or not np.isfinite(w): continue
        key = frozenset((a, b)); best[key] = max(best.get(key, -np.inf), w)
    low = (min(best.values()) - 1.0) if best else -1.0; s = [best.get(p, low) for p in pairs]; lab = [p in true for p in pairs]; au, f1 = _score(lab, s, len(true))
    return dict(auprc=au, auprc_x=au / (len(true) / len(pairs)), f1=f1)
