#!/usr/bin/env python3
"""Stand-ins for the TFs each method CALLS (not the common 320-TF stand-in universe). NOT FINAL.
[2026-12-03, user: "shouldn't the stand-in be for the TF the method calls - not common for all?"]
Pairs    : the 43,733 TF pairs + 368,247 v2 stand-in pairs (pdf_rule_per_tf_tfonly_standins_v2 chunks; Stage I, h0 > 0 in both genes).
Calls    : BH 0.1 / N = 22: TwINFER p_dir <= p* (TF-set BH); GRNBoost2 / GENIE3 share, SCODE |A|: top 22 TF pairs by larger side, direction = larger side
           (stand-in pairs called when larger side >= the same cutoff). = standins_v2_noh_score_twinfer.py / _score_other_methods_stage1.py.
Per method:
  (a) TF level : called TFs T_m (TFs with >= 1 call). TF side = calls of T_m over all their pairs; stand-in side = per draw one candidate per called TF
                 (uniform over its K_t, a gene once per draw when possible, 1,000 draws, seed 20261203), its calls over its own Stage I pairs with that TF's targets.
                 fold (per substitution) = TF forward calls / mean stand-in forward calls; also per 10k pairs; p = (1 + # draws stand-in >= TF) / 1,001.
  (b) edge level: for each called edge t -> y (or y -> t), the fraction of t's candidates s whose s -> y pair (same direction) is called; and the fraction whose
                 s - y pair is in the set at all (passes Stage I with h > 0).
  Selection baseline: (a) conditions on TFs that the method called, so the TF side has >= 1 call by construction. A RANDOM method (iid uniform scores for
                 every TF and stand-in pair direction, top 22 TF pairs) run through the same steps (200 repeats) gives the fold that selection alone produces.
Output   : standins_v2_noh_20261203/per_called_tf/{summary.csv, per_tf.csv, per_edge.csv, random_baseline.csv}
Runtime  : ~2 min, < 3 GB: login node."""
import glob, os
import numpy as np, pandas as pd

N0 = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; MN = f"{N0}/matched_null_20261122_newpkg_anycell"
SF = f"{N0}/standins_v2_noh_20261203"; OUT = f"{SF}/per_called_tf"; os.makedirs(OUT, exist_ok=True)
NDRAW, NRAND, NCALL, FDR = 1000, 200, 22, 0.1
fs = sorted(glob.glob(f"{MN}/pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk*.csv.gz")); assert len(fs) == 16
A = pd.concat([pd.read_csv(f, usecols=["set", "x", "y", "replaces_TF", "p_dir_fw", "p_dir_rv"]) for f in fs], ignore_index=True)
T = A[A.set == "TF with its target"].reset_index(drop=True); S = A[A.set == "stand-in v2"].reset_index(drop=True); del A
assert len(T) == 43733 and len(S) == 368247
CAND = pd.read_csv(f"{SF}/candidates.csv"); CT = {t: CAND[CAND.TF == t].sort_values("rank").cand.values for t in T.x.unique()}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q


CALLS = {}   # method -> (T fw, T rv, S fw, S rv) booleans
PT = np.r_[T.p_dir_fw.fillna(1).values, T.p_dir_rv.fillna(1).values]; ps = float(PT[bh(PT) <= FDR].max())
CALLS["TwINFER"] = (T.p_dir_fw.fillna(1).values <= ps, T.p_dir_rv.fillna(1).values <= ps, S.p_dir_fw.fillna(1).values <= ps, S.p_dir_rv.fillna(1).values <= ps)
GG = list(np.load(f"{N0}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True)["genes"]); gi = pd.Series(np.arange(len(GG)), index=GG)


def load(m):   # = standins_v2_noh_score_other_methods_stage1.py
    if m in ("GRNBoost2", "GENIE3"):
        fn = {"GRNBoost2": f"{N0}/other_methods/grnboost2/importance_ALL.npz", "GENIE3": f"{N0}/other_methods/genie3_allgenes_universe/genie3/importance_ALL_combined.npz"}[m]
        Z = np.load(fn, allow_pickle=True); assert list(Z["genes"]) == GG; I = Z["importance"].astype(np.float32); t = I.sum(0); t[t == 0] = 1; I /= t[None, :]; return I
    SG = open(f"{N0}/other_methods/inputs/scode_ALL_dptclip_universe/genes.txt").read().split(); assert set(SG) == set(GG)
    Am = np.load(f"{N0}/other_methods/scode/scode_ALL_dptclip_universe_niter100/meanA_float32.npy", mmap_mode="r"); o = pd.Series(np.arange(len(SG)), index=SG)[GG].values
    return np.abs(np.asarray(Am)[np.ix_(o, o)]).T.copy()


def topn(fw, rv, sfw, srv, n=NCALL):
    s = np.maximum(fw, rv); o = np.sort(s)[::-1]; assert o[n - 1] > o[n], "tie"; c = o[n - 1]; sb = np.maximum(sfw, srv)
    return (s >= c) & (fw > rv), (s >= c) & (rv > fw), (sb >= c) & (sfw > srv), (sb >= c) & (srv > sfw)


tx, ty, sx, sy = gi[T.x].values, gi[T.y].values, gi[S.x].values, gi[S.y].values
for m in ("GRNBoost2", "GENIE3", "SCODE"):
    M = load(m); CALLS[m] = topn(M[tx, ty].astype(float), M[ty, tx].astype(float), M[sx, sy].astype(float), M[sy, sx].astype(float)); del M
EXP = {"TwINFER": (21, 1), "GRNBoost2": (16, 6), "GENIE3": (14, 8), "SCODE": (10, 12)}
for m, (a, b, _, _) in CALLS.items(): assert (int(a.sum()), int(b.sum())) == EXP[m], (m, a.sum(), b.sum())
print(f"TwINFER p* = {ps:.3e}; TF calls fw/rv:", {m: EXP[m] for m in CALLS}, flush=True)

npT = T.groupby("x").size().to_dict(); skey = list(zip(S.replaces_TF, S.x)); sidx = pd.Series(np.arange(len(S)), index=pd.MultiIndex.from_arrays([S.replaces_TF, S.x, S.y]))
Sg = pd.DataFrame({"t": S.replaces_TF, "c": S.x}); npS = Sg.groupby(["t", "c"]).size().to_dict()


def analyse(tf_fw, tf_rv, s_fw, s_rv, rng, edges=False):
    called = tf_fw | tf_rv; TFc = sorted(T.x[called].unique())
    Tf = pd.DataFrame({"x": T.x, "f": tf_fw, "r": tf_rv}).groupby("x")[["f", "r"]].sum()
    Sc = pd.DataFrame({"t": S.replaces_TF, "c": S.x, "f": s_fw, "r": s_rv}).groupby(["t", "c"])[["f", "r"]].sum()
    pf, pr = Sc.f.to_dict(), Sc.r.to_dict()
    F_tf, R_tf, P_tf = int(Tf.f[TFc].sum()), int(Tf.r[TFc].sum()), int(sum(npT[t] for t in TFc))
    F, R, P = np.zeros(NDRAW), np.zeros(NDRAW), np.zeros(NDRAW)
    for d in range(NDRAW):
        used = set()
        for t in rng.permutation(TFc):
            cs = CT[t]; free = [k for k in rng.permutation(len(cs)) if cs[k] not in used]; c = cs[free[0] if free else rng.integers(len(cs))]; used.add(c)
            F[d] += pf.get((t, c), 0); R[d] += pr.get((t, c), 0); P[d] += npS.get((t, c), 0)
    res = dict(n_called_TFs=len(TFc), TF_pairs=P_tf, TF_fw=F_tf, TF_rv=R_tf, TF_net=F_tf - R_tf, si_pairs_mean=P.mean(), si_fw_mean=F.mean(), si_rv_mean=R.mean(),
               si_fw_hi=float(np.percentile(F, 97.5)), fold_fw=F_tf / F.mean() if F.mean() else np.inf, si_net_mean=(F - R).mean(),
               excess_net=(F_tf - R_tf) - (F - R).mean(), p_fw=(1 + int((F >= F_tf).sum())) / (NDRAW + 1), p_net=(1 + int(((F - R) >= F_tf - R_tf).sum())) / (NDRAW + 1),
               TF_fw_per10k=F_tf / P_tf * 1e4, si_fw_per10k_mean=float(np.mean(F / np.maximum(P, 1) * 1e4)))
    res["fold_fw_per10k"] = res["TF_fw_per10k"] / res["si_fw_per10k_mean"] if res["si_fw_per10k_mean"] else np.inf
    if not edges: return res, None, None
    pt = pd.DataFrame([dict(TF=t, TF_pairs=npT[t], TF_fw=int(Tf.f[t]), TF_rv=int(Tf.r[t]), K_t=len(CT[t]), si_fw_mean=float(np.mean([pf.get((t, c), 0) for c in CT[t]])),
                            si_rv_mean=float(np.mean([pr.get((t, c), 0) for c in CT[t]])), si_pairs_mean=float(np.mean([npS.get((t, c), 0) for c in CT[t]]))) for t in TFc])
    er = []
    for i in np.flatnonzero(called):
        t, y, fwd = T.x[i], T.y[i], bool(tf_fw[i]); hit = pres = 0
        for c in CT[t]:
            j = sidx.get((t, c, y))
            if j is not None: pres += 1; hit += bool(s_fw[j] if fwd else s_rv[j])
        er.append(dict(TF=t, target=y, direction="TF -> target" if fwd else "target -> TF", K_t=len(CT[t]), frac_standin_pair_present=pres / len(CT[t]), frac_standin_called_same_dir=hit / len(CT[t])))
    return res, pt, pd.DataFrame(er)


summ, pts, ers = [], [], []
for m, c4 in CALLS.items():
    r, pt, er = analyse(*c4, np.random.default_rng(20261203), edges=True); summ.append(dict(method=m, **r)); pts.append(pt.assign(method=m)); ers.append(er.assign(method=m))
    print(m, "done", flush=True)
rr = np.random.default_rng(7); rb = []
for k in range(NRAND):   # random method: selection baseline
    c4 = topn(rr.random(len(T)), rr.random(len(T)), rr.random(len(S)), rr.random(len(S)))
    r, _, _ = analyse(*c4, np.random.default_rng(k)); rb.append(r)
RB = pd.DataFrame(rb); RB.to_csv(f"{OUT}/random_baseline.csv", index=False)
SM = pd.DataFrame(summ); ER = pd.concat(ers, ignore_index=True)
SM["edge_frac_standin_called_mean"] = SM.method.map(ER.groupby("method").frac_standin_called_same_dir.mean())
SM["edge_frac_standin_present_mean"] = SM.method.map(ER.groupby("method").frac_standin_pair_present.mean())
SM = pd.concat([SM, pd.DataFrame([dict(method="random (median of 200)", **RB.median().to_dict())])], ignore_index=True)
SM.to_csv(f"{OUT}/summary.csv", index=False); pd.concat(pts).to_csv(f"{OUT}/per_tf.csv", index=False); ER.to_csv(f"{OUT}/per_edge.csv", index=False)
pd.set_option("display.width", 300); print(SM.round(3).to_string(index=False))
print("random baseline fold_fw 2.5/50/97.5 %:", np.percentile(RB.fold_fw.replace(np.inf, np.nan).dropna(), [2.5, 50, 97.5]).round(2),
      "| fold per 10k:", np.percentile(RB.fold_fw_per10k.replace(np.inf, np.nan).dropna(), [2.5, 50, 97.5]).round(2))
