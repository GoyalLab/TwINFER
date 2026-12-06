#!/usr/bin/env python3
"""Direction calls of SCODE runs with different time variables, any-cell hq 0.05 TF-only set (1,257 pairs, 282 genes). NOT FINAL.
[2026-11-25, user: "score the scode time tests when done"] Runs: scode_ALL_dpt_any005 (reference, DPT ranks, pooled), scode_ALL_realtime_any005 (real time 0/15, pooled), scode_T15_dpt_any005 (15 h cells, DPT).
Per run (score(x -> y) = |A[y, x]|, as scode_tfset_calls_anycell005.py): (1) larger side TF-first / target-first over all 1,257 pairs and over TwINFER's 40 calls;
(2) consistent calls (same larger side in all 6 repeats); (3) top 40 directed entries of |A| over the 2 x 1,257 TF-pair entries: TF -> target / target -> TF, distinct pairs, overlap with TwINFER's 40.
usage: scode_time_tests_calls_anycell005.py [run ...]  (default: the three above; a run without meanA.txt is skipped)
Output: comparison/scode_time_tests_anycell005/{summary.csv, tf_pairs_<run>.csv}"""
import os, sys, numpy as np, pandas as pd
N = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; OUT = f"{N}/comparison/scode_time_tests_anycell005"; os.makedirs(OUT, exist_ok=True)
RUNS = sys.argv[1:] or ["scode_ALL_dpt_any005", "scode_ALL_realtime_any005", "scode_T15_dpt_any005"]
T = pd.read_csv(f"{N}/comparison/anycell_hq005_tfpairs_pdf_calls.csv.gz", usecols=["x", "y", "pdf_call"]); tw = (T.pdf_call != "none").values; rows = []
for run in RUNS:
    S = f"{N}/other_methods/scode/{run}"
    if not os.path.exists(f"{S}/meanA.txt"): print("skip (no meanA.txt):", run); continue
    G = open(f"{N}/other_methods/inputs/{run}/genes.txt").read().split(); gi = pd.Series(np.arange(len(G)), index=G); A = np.loadtxt(f"{S}/meanA.txt"); assert A.shape == (len(G), len(G)) and T.x.isin(gi.index).all() and T.y.isin(gi.index).all()
    ix, iy = gi[T.x].values, gi[T.y].values; fw, rv = np.abs(A[iy, ix]), np.abs(A[ix, iy]); first = fw > rv; tgt = rv > fw
    runs = [np.loadtxt(f"{S}/out_{k}/A.txt") for k in range(1, 7)]; nf = sum((np.abs(r[iy, ix]) > np.abs(r[ix, iy])).astype(int) for r in runs); cons_f, cons_t = nf == 6, nf == 0
    v = np.r_[fw, rv]; o = np.argsort(-v, kind="stable"); assert v[o[39]] > v[o[40]]; t = o[:40]; isfw = t < len(T); pairs = np.unique(np.where(isfw, t, t - len(T))); m = np.zeros(len(T), bool); m[pairs] = True
    rows.append(dict(run=run, cells=int(np.loadtxt(f"{N}/other_methods/inputs/{run}/time.tsv", usecols=1, delimiter="\t").size), pairs=len(T), TF_first=int(first.sum()), target_first=int(tgt.sum()), ties=int((~first & ~tgt).sum()),
                     calls40_TF_first=int((first & tw).sum()), calls40_target_first=int((tgt & tw).sum()), consistent_TF_first=int(cons_f.sum()), consistent_target_first=int(cons_t.sum()), inconsistent=int((~cons_f & ~cons_t).sum()),
                     top40_TF_to_target=int(isfw.sum()), top40_target_to_TF=int((~isfw).sum()), top40_distinct_pairs=len(pairs), top40_overlap_twinfer=int((m & tw).sum())))
    T.assign(A_fw=fw, A_rv=rv, scode=np.where(first, "TF-first", np.where(tgt, "target-first", "tie")), runs_TF_first=nf).to_csv(f"{OUT}/tf_pairs_{run}.csv", index=False)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/summary.csv", index=False); pd.set_option("display.width", 250); print(D.T.to_string())
