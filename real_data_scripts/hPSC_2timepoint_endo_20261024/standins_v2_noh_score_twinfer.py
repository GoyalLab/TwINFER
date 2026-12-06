#!/usr/bin/env python3
"""TwINFER on the v2 stand-ins: direction calls of stand-in pairs at the TF set's BH p*, per draw. NOT FINAL.
[2026-12-03, user: stand-ins v2 for the TF edges -> "twinfer?" -> "yes"]
[2026-12-03 evening, user: "yes" -> also the variant stand-in builds nocovary / nohgate (job 4744626); settings: VARIANTS below]
Input  : analysis_data/hpsc_cross_correlation/matched_null_20261122_newpkg_anycell/pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk{00..15}.csv.gz
         (run_pdf_rule_standins_v2_array.sbatch: PDF-rule p_dir for the 43,733 TF pairs + the v2 stand-in pairs, Stage I, h0 > 0 in both genes);
         + pdf_rule_per_tf_tfonly_standins_variants/pairs_chunk*.csv.gz (p_dir of the variant stand-in pairs not in v2; run_standins_v2_noh_build_variants.sbatch);
         standins_v2_noh_20261203{VAR}/candidates.csv (K_t stand-ins per TF) and standin_pairs_stage1.csv.gz (pairs: standins_variant_pairs.py).
Checks : the TF pairs reproduce pdf_rule_per_tf_tfonly_q05hpos p_dir_fw / p_dir_rv (same seeds; reported as max |diff| and # differing);
         TF calls at BH 0.05 / 0.1 = 13 / 0 and 21 / 1 (the four-method bar plots); stand-in pair counts and p_dir lookup (standins_variant_pairs.py).
Rule   : BH over both directions of the 43,733 TF pairs ALONE -> p* = largest p with q <= FDR; a stand-in pair direction is called when its p_dir <= p*
         (the project rule: BH on the TF set, stand-ins at the same p*). 'first' = stand-in -> target, 'target' = target -> stand-in.
Draws  : 1,000 (seed 20261203, restarted for every build), one candidate per TF of the TF set (uniform over its K_t candidates, a gene once per draw when possible,
         as the other-method scoring); a candidate without stand-in pairs (no Stage I pair with h > 0) contributes 0 calls. Per draw: stand-in calls first / target.
Output : standins_v2_noh_20261203{VAR}/twinfer/{per_candidate_counts.csv, draws.csv, summary.csv, settings.json}; summary also without MIXL1 / MESP1 / GATA6
         (the 3 TFs whose stand-ins needed the wider h gate in v2).
Usage  : python standins_v2_noh_score_twinfer.py      Runtime: ~1 min per build, < 3 GB."""
import glob, json, os
import numpy as np, pandas as pd
from standins_variant_pairs import load_tf_and_lookup, standin_pairs

# ---- settings ----
# VARIANTS = ["", "_nocovary", "_nohgate"]   # stand-in builds standins_v2_noh_20261203{VAR}; "" = v2   # [2026-12-03 evening replaced: + nocovary_nohgate]
# VARIANTS = ["", "_nocovary", "_nohgate", "_nocovary_nohgate"]   # [2026-12-03 night replaced: + nocovary_nohgate_nohdist]
VARIANTS = ["", "_nocovary", "_nohgate", "_nocovary_nohgate", "_nocovary_nohgate_nohdist"]   # stand-in builds standins_v2_noh_20261203{VAR}; "" = v2
NDRAW = 1000; SEED = 20261203; WIDE = ["MIXL1", "MESP1", "GATA6"]

N0 = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; MN = f"{N0}/matched_null_20261122_newpkg_anycell"
# SF = f"{N0}/standins_v2_noh_20261203"; OUT = f"{SF}/twinfer"; os.makedirs(OUT, exist_ok=True)   # [2026-12-03 evening replaced: per build in the loop below]
# NDRAW = 1000; rng = np.random.default_rng(20261203); WIDE = ["MIXL1", "MESP1", "GATA6"]   # [replaced: settings above; rng per build]
# cols = ["set", "x", "y", "replaces_TF", "p_dir_fw", "p_dir_rv", "h0_x", "h0_y"]
# fs = sorted(glob.glob(f"{MN}/pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk*.csv.gz")); assert len(fs) == 16, len(fs)
# A = pd.concat([pd.read_csv(f, usecols=cols) for f in fs], ignore_index=True)
# T = A[A.set == "TF with its target"].reset_index(drop=True); S = A[A.set == "stand-in v2"].reset_index(drop=True); del A
# assert len(T) == 43733 and not T.duplicated(["x", "y"]).any(), len(T)
# assert len(S) == 368247 and not S.duplicated(["replaces_TF", "x", "y"]).any(), len(S)
T, S2, LK = load_tf_and_lookup()   # same T as before (v2 chunks); the asserts moved into standins_variant_pairs.py

# check: TF pairs = the q05hpos run
Q = pd.read_csv(f"{MN}/pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz", usecols=["x", "y", "pass_stage1_15h", "q_h0_x", "q_h0_y", "p_dir_fw", "p_dir_rv"])
Q = Q[Q.pass_stage1_15h & (Q.q_h0_x <= .5) & (Q.q_h0_y <= .5)]; M_ = T.merge(Q, on=["x", "y"], suffixes=("", "_ref"), validate="1:1"); assert len(M_) == 43733
for d in ("fw", "rv"):
    a_, b_ = M_[f"p_dir_{d}"].fillna(1).values, M_[f"p_dir_{d}_ref"].fillna(1).values
    print(f"check TF p_dir_{d} vs q05hpos: max |diff| {np.abs(a_ - b_).max():.2e}, # differing (> 1e-12) {int((np.abs(a_ - b_) > 1e-12).sum())}")


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q


PT = np.r_[T.p_dir_fw.fillna(1).values, T.p_dir_rv.fillna(1).values]; q = bh(PT); n = len(T)
CUT = {}
for fdr in (0.05, 0.1):
    ps = float(PT[q <= fdr].max()); f_, r_ = int((q[:n] <= fdr).sum()), int((q[n:] <= fdr).sum()); CUT[fdr] = (ps, f_, r_)
    print(f"BH {fdr}: p* = {ps:.3e}, TF calls {f_} / {r_}")
assert CUT[0.05][1:] == (13, 0) and CUT[0.1][1:] == (21, 1), CUT

for VAR in VARIANTS:
    print(f"==== stand-in build standins_v2_noh_20261203{VAR} ====", flush=True)
    SF = f"{N0}/standins_v2_noh_20261203{VAR}"; OUT = f"{SF}/twinfer"; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(SEED)
    S = standin_pairs(VAR, S2, LK); print(f"stand-in pairs (Stage I, h > 0): {len(S)}")

    # per candidate: stand-in calls at p*
    CAND = pd.read_csv(f"{SF}/candidates.csv"); TFS = sorted(T.x.unique()); assert set(TFS) <= set(CAND.TF), "TF without stand-ins"
    CT = {t: CAND[CAND.TF == t].sort_values("rank").cand.values for t in TFS}
    g = S.groupby(["replaces_TF", "x"]); rows = []
    for t in TFS:
        for c in CT[t]:
            d_ = g.get_group((t, c)) if (t, c) in g.groups else S.iloc[:0]
            r = dict(TF=t, cand=c, n_pairs=len(d_))
            for fdr, (ps, _, _) in CUT.items(): r[f"first_{fdr}"], r[f"target_{fdr}"] = int((d_.p_dir_fw <= ps).sum()), int((d_.p_dir_rv <= ps).sum())
            rows.append(r)
    PC = pd.DataFrame(rows); PC.to_csv(f"{OUT}/per_candidate_counts.csv", index=False)
    tf_pairs = T.groupby("x").size()

    # draws (one candidate per TF, a gene once per draw when possible)
    pick = []
    for d in range(NDRAW):
        used, ch = set(), {}
        for t in rng.permutation(TFS):
            cs = CT[t]; free = [k for k in rng.permutation(len(cs)) if cs[k] not in used]; k = free[0] if free else rng.integers(len(cs)); ch[t] = cs[k]; used.add(cs[k])
        pick.append(ch)
    key = PC.set_index(["TF", "cand"]); drows, summ = [], []
    for d, ch in enumerate(pick):
        sub = key.loc[list(ch.items())]; w = ~sub.index.get_level_values(0).isin(WIDE)
        drows.append(dict(draw=d, n_pairs=int(sub.n_pairs.sum()), **{f"{a}_{fdr}": int(sub[f"{a}_{fdr}"].sum()) for fdr in CUT for a in ("first", "target")},
                          **{f"{a}_{fdr}_no3": int(sub[w][f"{a}_{fdr}"].sum()) for fdr in CUT for a in ("first", "target")}))
    D = pd.DataFrame(drows); D.to_csv(f"{OUT}/draws.csv", index=False)
    Tw = T[~T.x.isin(WIDE)]
    for fdr, (ps, f_, r_) in CUT.items():
        for tag, sfx, (tf_f, tf_t) in (("all TFs", "", (f_, r_)), ("without MIXL1 / MESP1 / GATA6", "_no3", (int((Tw.p_dir_fw.fillna(1) <= ps).sum()), int((Tw.p_dir_rv.fillna(1) <= ps).sum())))):
            F, R = D[f"first_{fdr}{sfx}"].values, D[f"target_{fdr}{sfx}"].values
            summ.append(dict(fdr=fdr, p_star=ps, tfs=tag, TF_first=tf_f, TF_target=tf_t, TF_pairs=int(len(T) if not sfx else len(Tw)), standin_pairs_median=float(D.n_pairs.median()),
                             standin_first_mean=F.mean(), standin_target_mean=R.mean(), standin_first_median=float(np.median(F)), standin_target_median=float(np.median(R)),
                             standin_first_hi=float(np.percentile(F, 97.5)), standin_target_hi=float(np.percentile(R, 97.5)),
                             p_first=(1 + int((F >= tf_f).sum())) / (NDRAW + 1), p_target=(1 + int((R >= tf_t).sum())) / (NDRAW + 1)))
    SM = pd.DataFrame(summ); SM.to_csv(f"{OUT}/summary.csv", index=False); pd.set_option("display.width", 250); print(SM.round(4).to_string(index=False))
    m = PC.groupby("TF")[["first_0.1", "target_0.1"]].mean(); print("largest mean stand-in first calls per TF (BH 0.1 p*):", m["first_0.1"].sort_values(ascending=False).head(6).round(2).to_dict())
    # json.dump(dict(NDRAW=NDRAW, seed=20261203, p_star={str(k): v[0] for k, v in CUT.items()}, wide=WIDE), open(f"{OUT}/settings.json", "w"), indent=1)   # [2026-12-03 evening replaced: + build]
    json.dump(dict(NDRAW=NDRAW, seed=SEED, p_star={str(k): v[0] for k, v in CUT.items()}, wide=WIDE, standin_build=f"standins_v2_noh_20261203{VAR}", n_standin_pairs=len(S)),
              open(f"{OUT}/settings.json", "w"), indent=1)
