#!/usr/bin/env python3
"""SCODE calls on the any-cell hq 0.05 TF set (1,257 pairs) and on TwINFER's 40 calls. NOT FINAL. [2026-11-24, user: 'can I have the calls for the TF-set - no need for stand-ins - both scode and genie3' / 'also check on scode']
SCODE run scode_ALL_dpt_any005 (job 3680735): 282 genes (same as GRNBoost2 TF-only fit), pooled cells, DPT, z 10, 6 runs (out_1..6), meanA = mean over runs. dx/dt = A x, A[i, j] = effect of j on i,
so score(x -> y) = |A[y, x]| (as compare_other_methods_direction.py). A is dense: every pair gets a larger side, there is no 'unlinked'.
Calls: (1) larger side of |meanA|; (2) consistent = the same larger side in all 6 runs (else 'inconsistent').
Output: comparison/scode_tfset_calls_anycell005/{tf_pairs.csv, summary.csv}"""
import os, numpy as np, pandas as pd
N = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; S = f"{N}/other_methods/scode/scode_ALL_dpt_any005"; OUT = f"{N}/comparison/scode_tfset_calls_anycell005"; os.makedirs(OUT, exist_ok=True)
G = open(f"{N}/other_methods/inputs/scode_ALL_dpt_any005/genes.txt").read().split(); gi = pd.Series(np.arange(len(G)), index=G); A = np.loadtxt(f"{S}/meanA.txt"); assert A.shape == (len(G), len(G))
runs = [np.loadtxt(f"{S}/out_{k}/A.txt") for k in range(1, 7)]; assert all(r.shape == A.shape for r in runs)
T = pd.read_csv(f"{N}/comparison/anycell_hq005_tfpairs_pdf_calls.csv.gz", usecols=["x", "y", "pdf_call"]); assert T.x.isin(gi.index).all() and T.y.isin(gi.index).all()
ix, iy = gi[T.x].values, gi[T.y].values
def side(M): fw, rv = np.abs(M[iy, ix]), np.abs(M[ix, iy]); return np.where(fw > rv, "TF-first", np.where(rv > fw, "target-first", "tie")), fw, rv
T["scode"], T["A_fw"], T["A_rv"] = side(A); R = np.array([side(r)[0] for r in runs]); T["runs_TF_first"] = (R == "TF-first").sum(0)
T["scode_consistent"] = np.where(T.runs_TF_first == 6, "TF-first", np.where(T.runs_TF_first == 0, "target-first", "inconsistent")); T.to_csv(f"{OUT}/tf_pairs.csv", index=False)
rows = []
for lab, m in (("all 1,257 TF pairs", np.ones(len(T), bool)), ("TwINFER's 40 calls (BH over TF set)", (T.pdf_call != "none").values)):
    for col in ("scode", "scode_consistent"):
        v = T.loc[m, col].value_counts(); rows.append(dict(pairs=lab, call=col, n=int(m.sum()), TF_first=int(v.get("TF-first", 0)), target_first=int(v.get("target-first", 0)), other=int(m.sum() - v.get("TF-first", 0) - v.get("target-first", 0))))
Sm = pd.DataFrame(rows); Sm.to_csv(f"{OUT}/summary.csv", index=False); print(Sm.to_string(index=False))
c = T[T.pdf_call != "none"]; print(pd.crosstab(c.pdf_call, c.scode)); print(pd.crosstab(c.pdf_call, c.scode_consistent))
print("per TF, share TF-first (meanA), all TF pairs:", T.groupby("x").scode.apply(lambda s: round((s == "TF-first").mean(), 2)).to_dict())
