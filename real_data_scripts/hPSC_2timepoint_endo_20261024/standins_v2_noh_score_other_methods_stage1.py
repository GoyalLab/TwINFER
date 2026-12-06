#!/usr/bin/env python3
"""GRNBoost2 / GENIE3 / SCODE on the v2 stand-ins, inside TwINFER's pair set (Stage I, h > 0 in both genes). NOT FINAL.
[2026-12-03, user: "yes, re-score them on the 43,733 pairs"] (standins_v2_noh_score_other_methods.py ranks over all 1,762,626 ChIP edges instead.)
[2026-12-03 evening, user: "yes" -> also the variant stand-in builds nocovary / nohgate (job 4744626); settings: VARIANTS below; pairs from standins_variant_pairs.py]
TF edges : the 43,733 TF -> target pairs of TwINFER's no-h set (pdf_rule_per_tf_tfonly_standins_v2 chunks, set "TF with its target").
Stand-ins: the 368,247 stand-in v2 pairs TwINFER scored (same chunks, set "stand-in v2": stand-in -> its TF's Stage I targets that pass Stage I with it, h > 0).
Scores   : as four_methods_top_calls.py: share = importance / target column sum (GRNBoost2, GENIE3 all-gene fits), |A| (SCODE all-gene fit, clipped DPT, 100 iter.);
           direction = larger side.
Cutoff   : N = TwINFER's calls (13 at BH 0.05, 22 at BH 0.1); cutoff = N-th largest larger-side score among the 43,733 TF pairs (no tie asserted); TF calls = top N.
           A stand-in pair is called when its larger side >= the cutoff (first = stand-in -> target, target = target -> stand-in).
Draws    : identical to standins_v2_noh_score_twinfer.py (same TFs, candidates, seed 20261203, same picking code) -> the same stand-in per TF per draw for all methods.
           Variant builds: their stand-in pairs (Stage I, h > 0; standins_variant_pairs.py) and candidates.csv; run standins_v2_noh_score_twinfer.py first (its draws.csv is checked).
Output   : standins_v2_noh_20261203{VAR}/other_methods_stage1/{per_candidate_counts.csv, draws.csv, summary.csv}; summary includes calls per 10k pairs.
Runtime  : ~1 min per build, < 3 GB (one dense matrix at a time): login node."""
import glob, json, os
import numpy as np, pandas as pd

from standins_variant_pairs import load_tf_and_lookup, standin_pairs

# ---- settings ----
# VARIANTS = ["", "_nocovary", "_nohgate"]   # stand-in builds standins_v2_noh_20261203{VAR}; "" = v2   # [2026-12-03 evening replaced: + nocovary_nohgate]
VARIANTS = ["", "_nocovary", "_nohgate", "_nocovary_nohgate"]   # stand-in builds standins_v2_noh_20261203{VAR}; "" = v2
NDRAW = 1000; SEED = 20261203; CUTS = {"BH 0.05": 13, "BH 0.1": 22}

N0 = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; MN = f"{N0}/matched_null_20261122_newpkg_anycell"
# SF = f"{N0}/standins_v2_noh_20261203"; OUT = f"{SF}/other_methods_stage1"; os.makedirs(OUT, exist_ok=True)
# NDRAW = 1000; rng = np.random.default_rng(20261203); CUTS = {"BH 0.05": 13, "BH 0.1": 22}
# fs = sorted(glob.glob(f"{MN}/pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk*.csv.gz")); assert len(fs) == 16
# A = pd.concat([pd.read_csv(f, usecols=["set", "x", "y", "replaces_TF"]) for f in fs], ignore_index=True)
# T = A[A.set == "TF with its target"].reset_index(drop=True); S = A[A.set == "stand-in v2"].reset_index(drop=True); del A
# assert len(T) == 43733 and len(S) == 368247   # [2026-12-03 evening replaced: settings above, pairs per build in the loop]
T, S2, LK = load_tf_and_lookup(); assert len(T) == 43733

GG = list(np.load(f"{N0}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True)["genes"]); gi = pd.Series(np.arange(len(GG)), index=GG)
# assert T.x.isin(gi.index).all() and T.y.isin(gi.index).all() and S.x.isin(gi.index).all() and S.y.isin(gi.index).all(), "pair gene not in the fits"   # [moved into the loop]
assert T.x.isin(gi.index).all() and T.y.isin(gi.index).all(), "pair gene not in the fits"


def load(m):
    """Dense matrix M with score(x -> y) = M[x, y] in the GRNBoost2 gene order (float32)."""
    if m in ("GRNBoost2", "GENIE3"):
        fn = {"GRNBoost2": f"{N0}/other_methods/grnboost2/importance_ALL.npz", "GENIE3": f"{N0}/other_methods/genie3_allgenes_universe/genie3/importance_ALL_combined.npz"}[m]
        Z = np.load(fn, allow_pickle=True); assert list(Z["genes"]) == GG; I = Z["importance"].astype(np.float32); t = I.sum(0); t[t == 0] = 1; I /= t[None, :]; return I
    SG = open(f"{N0}/other_methods/inputs/scode_ALL_dptclip_universe/genes.txt").read().split(); assert set(SG) == set(GG)
    Am = np.load(f"{N0}/other_methods/scode/scode_ALL_dptclip_universe_niter100/meanA_float32.npy", mmap_mode="r"); o = pd.Series(np.arange(len(SG)), index=SG)[GG].values
    return np.abs(np.asarray(Am)[np.ix_(o, o)]).T.copy()   # x -> y = |A[y, x]|


for VAR in VARIANTS:
    print(f"==== stand-in build standins_v2_noh_20261203{VAR} ====", flush=True)
    SF = f"{N0}/standins_v2_noh_20261203{VAR}"; OUT = f"{SF}/other_methods_stage1"; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(SEED)
    S = standin_pairs(VAR, S2, LK)[["replaces_TF", "x", "y"]].copy(); assert S.x.isin(gi.index).all() and S.y.isin(gi.index).all(), "pair gene not in the fits"
    # draws: the same code / order as standins_v2_noh_score_twinfer.py
    CAND = pd.read_csv(f"{SF}/candidates.csv"); TFS = sorted(T.x.unique()); CT = {t: CAND[CAND.TF == t].sort_values("rank").cand.values for t in TFS}
    pick = []
    for d in range(NDRAW):
        used, ch = set(), {}
        for t in rng.permutation(TFS):
            cs = CT[t]; free = [k for k in rng.permutation(len(cs)) if cs[k] not in used]; k = free[0] if free else rng.integers(len(cs)); ch[t] = cs[k]; used.add(cs[k])
        pick.append(ch)
    TW = pd.read_csv(f"{SF}/twinfer/draws.csv"); assert len(TW) == NDRAW
    npairs = S.groupby(["replaces_TF", "x"]).size().to_dict()   # plain dict: fast lookups in the draw sums
    _np = np.array([sum(npairs.get((t, c), 0) for t, c in ch.items()) for ch in pick]); assert (_np == TW.n_pairs.values).all(), "draws differ from the TwINFER scoring"

    tx, ty, sx, sy = gi[T.x].values, gi[T.y].values, gi[S.x].values, gi[S.y].values
    rows, drows, summ = [], [], []
    for m in ("GRNBoost2", "GENIE3", "SCODE"):
        M = load(m); fw, rv = M[tx, ty].astype(float), M[ty, tx].astype(float); s = np.maximum(fw, rv); o = np.sort(s)[::-1]
        sfw, srv = M[sx, sy].astype(float), M[sy, sx].astype(float); sb = np.maximum(sfw, srv); del M
        for lab, n in CUTS.items():
            assert o[n - 1] > o[n], (m, lab, "tie"); c = o[n - 1]; top = s >= c; tf_f, tf_t = int((top & (fw > rv)).sum()), int((top & (rv > fw)).sum())
            hit = sb >= c; S["f"], S["t"] = hit & (sfw > srv), hit & (srv > sfw)
            pc = S.groupby(["replaces_TF", "x"])[["f", "t"]].sum()
            rows.append(pc.reset_index().rename(columns={"replaces_TF": "TF", "x": "cand", "f": "first", "t": "target"}).assign(method=m, cutoff=lab))
            pf, pt = pc.f.to_dict(), pc.t.to_dict()
            F = np.array([sum(pf.get((t, cc), 0) for t, cc in ch.items()) for ch in pick]); R = np.array([sum(pt.get((t, cc), 0) for t, cc in ch.items()) for ch in pick])
            drows.append(pd.DataFrame(dict(method=m, cutoff=lab, draw=np.arange(NDRAW), n_pairs=_np, first=F, target=R)))
            rf, tfr = F / _np * 1e4, tf_f / len(T) * 1e4
            summ.append(dict(method=m, cutoff=lab, N=n, score_cutoff=c, TF_first=tf_f, TF_target=tf_t, standin_first_mean=F.mean(), standin_target_mean=R.mean(),
                             standin_first_hi=float(np.percentile(F, 97.5)), standin_target_hi=float(np.percentile(R, 97.5)),
                             p_first=(1 + int((F >= tf_f).sum())) / (NDRAW + 1), p_target=(1 + int((R >= tf_t).sum())) / (NDRAW + 1),
                             TF_first_per10k=tfr, standin_first_per10k_mean=rf.mean(), standin_first_per10k_hi=float(np.percentile(rf, 97.5)), p_first_per_pair=(1 + int((rf >= tfr).sum())) / (NDRAW + 1)))
        print(m, "done", flush=True)
    pd.concat(rows).to_csv(f"{OUT}/per_candidate_counts.csv", index=False); pd.concat(drows).to_csv(f"{OUT}/draws.csv", index=False)
    SM = pd.DataFrame(summ); SM.to_csv(f"{OUT}/summary.csv", index=False); pd.set_option("display.width", 260); print(SM.drop(columns="score_cutoff").round(3).to_string(index=False))
    # json.dump(dict(NDRAW=NDRAW, seed=20261203, CUTS=CUTS), open(f"{OUT}/settings.json", "w"), indent=1)   # [2026-12-03 evening replaced: + build]
    json.dump(dict(NDRAW=NDRAW, seed=SEED, CUTS=CUTS, standin_build=f"standins_v2_noh_20261203{VAR}", n_standin_pairs=len(S)), open(f"{OUT}/settings.json", "w"), indent=1)
