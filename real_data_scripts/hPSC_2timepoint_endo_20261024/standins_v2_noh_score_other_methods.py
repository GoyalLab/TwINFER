#!/usr/bin/env python3
"""GRNBoost2 / GENIE3 / SCODE on the v2 stand-ins (standins_v2_noh_build.py): direction calls of stand-in edges at each method's TF top-N cutoff. NOT FINAL.
[2026-12-03, user: stand-in definition for the TF edges -> "yes"]
TF edges : the 1,762,626 TF -> non-TF any-cell ChIP edges of four_methods_top_calls.py, same scores: share = importance / target column sum (GRNBoost2, GENIE3,
           all-gene fits), |A| (SCODE, all-gene fit, clipped DPT, 100 iterations); a pair's direction = its larger side.
Cutoff   : N = TwINFER's call count (no-h set): 13 / 11 (BH 0.05, Stage I / II) and 22 / 14 (BH 0.1). Cutoff = the N-th largest larger-side score of the TF
           edges (no tie at the cutoff, asserted); TF calls = top N (as the plots).
Stand-ins: stand-in s of TF t -> every ChIP target y of t (y != s), scored from the same fit: s -> y and y -> s. A stand-in edge is "called" when its larger side
           >= the cutoff; direction = larger side (s -> target = 'first', target -> s = 'target').
Draws    : 1,000 draws (seed 20261203), one candidate per TF (uniform over its K_t = 5-30 candidates; a gene used once per draw when possible, as the matched null) -> a stand-in universe of the same TFs
           and the same targets; per draw: stand-in calls first / target at each cutoff. Per (TF, candidate) counts are computed once; draws only sum.
Output   : <standins folder>/other_methods/{per_candidate_counts.csv.gz, draws.csv, summary.csv}
           summary: per method and N: TF calls (first / target), stand-in calls per draw (median, 2.5-97.5 %), mean first / target, p = (1 + # draws with
           stand-in first >= TF first) / 1,001.
Usage    : python standins_v2_noh_score_other_methods.py [standins folder (default: analysis_data/hpsc_cross_correlation/standins_v2_noh_20261203)]
Runtime  : a few minutes, < 3 GB (one dense float32 matrix at a time): login node OK.
"""
import json, os, sys
import numpy as np, pandas as pd

R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; N0 = f"{R}/analysis_data/hpsc_cross_correlation"
SF = sys.argv[1] if len(sys.argv) > 1 else f"{N0}/standins_v2_noh_20261203"; OUT = f"{SF}/other_methods"; os.makedirs(OUT, exist_ok=True)
CUTS = {"BH 0.05 Stage I": 13, "BH 0.05 Stage II": 11, "BH 0.1 Stage I": 22, "BH 0.1 Stage II": 14}
NDRAW = 1000; rng = np.random.default_rng(20261203)
LAMBERT = {l.strip().upper() for l in open("/gpfs/projects/b1255/yscher/Transcriptomic Distance/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}   # read only
CAND = pd.read_csv(f"{SF}/candidates.csv"); TFS = list(dict.fromkeys(CAND.TF))
CT = {t: CAND[CAND.TF == t].sort_values("rank").cand.values for t in TFS}; KT = np.array([len(CT[t]) for t in TFS]); K = int(KT.max())   # [v2] K_t varies by TF (5-30)
print("stand-ins:", len(CAND), "rows,", len(TFS), "TFs, K_t", KT.min(), "-", K, flush=True)

GG = list(np.load(f"{N0}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True)["genes"]); gi = pd.Series(np.arange(len(GG)), index=GG)
E = pd.read_csv("/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv", sep="\t", header=None, names=["x", "y"])   # read only
E = E[E.x.isin(gi.index) & E.y.isin(gi.index) & (E.x != E.y) & ~E.y.str.upper().isin(LAMBERT)].drop_duplicates().reset_index(drop=True); assert len(E) == 1762626, len(E)
chip = E.groupby("x").y.apply(lambda s: gi[s].values).to_dict()


def load(m):
    """Dense matrix M with score(x -> y) = M[x, y] in the GRNBoost2 gene order (float32)."""
    if m in ("GRNBoost2", "GENIE3"):
        fn = {"GRNBoost2": f"{N0}/other_methods/grnboost2/importance_ALL.npz", "GENIE3": f"{N0}/other_methods/genie3_allgenes_universe/genie3/importance_ALL_combined.npz"}[m]
        Z = np.load(fn, allow_pickle=True); assert list(Z["genes"]) == GG; I = Z["importance"].astype(np.float32); t = I.sum(0); t[t == 0] = 1; I /= t[None, :]; return I   # share: / target column sum
    SG = open(f"{N0}/other_methods/inputs/scode_ALL_dptclip_universe/genes.txt").read().split(); assert set(SG) == set(GG)
    A = np.load(f"{N0}/other_methods/scode/scode_ALL_dptclip_universe_niter100/meanA_float32.npy", mmap_mode="r"); o = pd.Series(np.arange(len(SG)), index=SG)[GG].values
    return np.abs(np.asarray(A)[np.ix_(o, o)]).T.copy()   # x -> y = |A[y, x]|  ->  M[x, y]


rows, summ, draws_out = [], [], []
# the same draws for every method: one candidate per TF, a gene once per draw
pick = np.empty((NDRAW, len(TFS)), int)
for d in range(NDRAW):
    used = set()
    for j in rng.permutation(len(TFS)):
        cands = CT[TFS[j]]; kt = len(cands)
        free = [k for k in rng.permutation(kt) if cands[k] not in used]; k = free[0] if free else rng.integers(kt); pick[d, j] = k; used.add(cands[k])
for m in ("GRNBoost2", "GENIE3", "SCODE"):
    M = load(m); ex, ey = gi[E.x].values, gi[E.y].values; fw, rv = M[ex, ey].astype(float), M[ey, ex].astype(float); s = np.maximum(fw, rv); o = np.sort(s)[::-1]
    cut = {}
    for lab, n in CUTS.items():
        assert o[n - 1] > o[n], (m, lab, "tie at the cutoff"); top = s >= o[n - 1]; cut[lab] = (o[n - 1], int((top & (fw > rv)).sum()), int((top & (rv > fw)).sum()))
    if m == "GRNBoost2": assert cut["BH 0.1 Stage I"][1:] == (15, 7) and cut["BH 0.05 Stage I"][1:] == (8, 5), cut   # = four_methods_top_calls_noh(_bh0p1)_plot_data.csv
    if m == "GENIE3": assert cut["BH 0.1 Stage I"][1:] == (14, 8), cut
    if m == "SCODE": assert cut["BH 0.1 Stage I"][1:] == (9, 13), cut
    cnt = np.zeros((len(TFS), K, len(CUTS), 2), int)
    for j, t in enumerate(TFS):
        cands = CT[t]; yt = chip[t]
        for k, c in enumerate(cands):
            ci = gi[c]; y = yt[yt != ci]; f_, r_ = M[ci, y].astype(float), M[y, ci].astype(float); b = np.maximum(f_, r_)
            for l, lab in enumerate(CUTS):
                hit = b >= cut[lab][0]; cnt[j, k, l] = (int((hit & (f_ > r_)).sum()), int((hit & (r_ > f_)).sum()))
                rows.append(dict(method=m, cutoff=lab, TF=t, cand=c, n_edges=len(y), first=cnt[j, k, l, 0], target=cnt[j, k, l, 1]))
    del M
    for l, lab in enumerate(CUTS):
        D = cnt[np.arange(len(TFS))[None, :], pick, l].sum(1)   # (NDRAW, 2)
        tf_f, tf_t = cut[lab][1:]
        draws_out.append(pd.DataFrame(dict(method=m, cutoff=lab, draw=np.arange(NDRAW), first=D[:, 0], target=D[:, 1])))
        summ.append(dict(method=m, cutoff=lab, N=CUTS[lab], score_cutoff=cut[lab][0], TF_first=tf_f, TF_target=tf_t,
                         standin_calls_median=float(np.median(D.sum(1))), standin_calls_lo=float(np.percentile(D.sum(1), 2.5)), standin_calls_hi=float(np.percentile(D.sum(1), 97.5)),
                         standin_first_mean=float(D[:, 0].mean()), standin_target_mean=float(D[:, 1].mean()),
                         standin_first_median=float(np.median(D[:, 0])), standin_target_median=float(np.median(D[:, 1])),
                         p_first=(1 + int((D[:, 0] >= tf_f).sum())) / (NDRAW + 1), p_target=(1 + int((D[:, 1] >= tf_t).sum())) / (NDRAW + 1)))
    print(m, "done", flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/per_candidate_counts.csv.gz", index=False); pd.concat(draws_out).to_csv(f"{OUT}/draws.csv", index=False)
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/summary.csv", index=False); pd.set_option("display.width", 250); print(S.drop(columns=["score_cutoff"]).to_string(index=False))
json.dump(dict(NDRAW=NDRAW, seed=20261203, CUTS=CUTS, standins=SF), open(f"{OUT}/settings.json", "w"), indent=1)
