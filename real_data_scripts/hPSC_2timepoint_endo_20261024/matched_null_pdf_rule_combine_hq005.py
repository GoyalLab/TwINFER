#!/usr/bin/env python3
"""hq 0.05 PDF-rule per-TF stand-in test from saved per-pair p-values: job 3654314 pairs + the missing hq 0.05 stand-in pairs (EXTRA05 run). NOT FINAL.
[2026-11-23 night, user: "why full job? we can run just the stand-in pairs and add error correction on top?" -> "yes"]
Inputs: matched_null_20261122_newpkg/pdf_rule_per_tf/pairs.csv.gz (3654314: TF + stand-in rows with cand_hq0.1; per-pair p_dir_fw / p_dir_rv)
        + matched_null_20261122_newpkg/pdf_rule_per_tf_extra05/pairs.csv.gz (the 2,137 hq 0.05 stand-in rows the cand_hq0.1 prefilter dropped).
        Each pair's PDF p (re-pairing + refinement, sigma_k, sign rule) depends only on that pair, so the two files combine.
hq 0.05 set: TF rows heritable x, y at 0.05 (755) + stand-in rows cand_hq0.05 & Stage I & heritable at 0.05 (15,905; asserted).
Calls : ONE BH over both directions of all those pairs (joint, as the PDF), q <= 0.05; first = x -> y passes, target = y -> x passes.
Draws : seed 20261123, the procedure of matched_null_pdf_rule_per_tf.py; the 1,000 hq 0.1 draws are generated first (and discarded) so the hq 0.05
        draws are the same as in 3654314 / the clone-axes and GRNBoost2 runs. Readouts as matched_null_pdf_rule_per_tf.py (set level, per TF, spread, LOO).
Output: matched_null_20261122_newpkg/pdf_rule_per_tf_hq005_fixed/{set_level.csv, per_tf.csv, widespread.csv, leave_one_out.csv}
"""
import os
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon

if __name__ == "__main__":
    F = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/matched_null_20261122_newpkg"; OUT = f"{F}/pdf_rule_per_tf_hq005_fixed"; os.makedirs(OUT, exist_ok=True)
    NDRAW = 1000; hq = 0.05
    A = pd.read_csv(f"{F}/pdf_rule_per_tf/pairs.csv.gz"); X = pd.read_csv(f"{F}/pdf_rule_per_tf_extra05/pairs.csv.gz")
    assert not set(map(tuple, X[["replaces_TF", "x", "y"]].values)) & set(map(tuple, A[["replaces_TF", "x", "y"]].values)), "extra rows overlap"
    T = pd.concat([A, X], ignore_index=True); CAND = pd.read_csv(f"{F}/candidates.csv"); isTF = (T.set == "TF with its target").values
    hx, hy = T[f"heritable_x_hq{hq}"].values, T[f"heritable_y_hq{hq}"].values
    iT = np.flatnonzero(isTF & hx & hy); dec = np.flatnonzero(T[f"cand_hq{hq}"].values & T.pass_stage1_15h.values & ~isTF & hx & hy)
    assert len(iT) == 755 and len(dec) == 15905, (len(iT), len(dec)); print("hq 0.05: TF pairs", len(iT), "stand-in pairs", len(dec), "(of which added now", len(X), ")")

    def bh(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q

    allr = np.r_[iT, dec]; n = len(allr); q = bh(np.nan_to_num(np.r_[T.p_dir_fw.values[allr], T.p_dir_rv.values[allr]], nan=1.))
    CF, CR = np.zeros(len(T), bool), np.zeros(len(T), bool); CF[allr], CR[allr] = q[:n] <= .05, q[n:] <= .05
    print(f"joint BH over {n} pairs x 2: first {int(CF[allr].sum())}, target {int(CR[allr].sum())}")
    rng = np.random.default_rng(20261123)

    def draws(tfs, byTF):
        out = []
        for _ in range(NDRAW):
            used, pick = set(), []
            for t in tfs:
                c = [g for g in rng.permutation(byTF[t]) if g not in used]; g = c[0] if c else rng.choice(byTF[t]); used.add(g); pick.append((t, g))
            out.append(pick)
        return out

    T1 = sorted(set(T.x.values[isTF & T["heritable_x_hq0.1"].values & T["heritable_y_hq0.1"].values]))
    draws(T1, {t: g.cand.values for t, g in CAND[CAND.hq == 0.1].groupby("TF")})   # consume the hq 0.1 draws, as in the original job
    TFS = sorted(set(T.x.values[iT])); byTF = {t: g.cand.values for t, g in CAND[CAND.hq == hq].groupby("TF")}; didx = {k: dec[v] for k, v in T.iloc[dec].groupby(["replaces_TF", "x"]).indices.items()}
    tf_of = T.x.values[iT]; tf_f = {t: int(CF[iT][tf_of == t].sum()) for t in TFS}; tf_r = {t: int(CR[iT][tf_of == t].sum()) for t in TFS}; tf_n = {t: int((tf_of == t).sum()) for t in TFS}
    nf, nt, slot = [], [], {t: [] for t in TFS}
    for pick in draws(TFS, byTF):
        f_ = r_ = 0
        for t, g in pick:
            rr = didx.get((t, g), np.array([], int)); a, b = int(CF[rr].sum()), int(CR[rr].sum()); f_ += a; r_ += b; slot[t].append((a, b, len(rr)))
        nf.append(f_); nt.append(r_)
    nf, nt = np.array(nf), np.array(nt); TFf, TFt = sum(tf_f.values()), sum(tf_r.values())
    SL = dict(hq=hq, TFs=len(TFS), TF_pairs=len(iT), TF_first=TFf, TF_target=TFt, null_first_median=np.median(nf), null_first_hi=np.percentile(nf, 97.5),
              null_target_median=np.median(nt), p_first=(1 + (nf >= TFf).sum()) / (1 + NDRAW), p_net=(1 + ((nf - nt) >= (TFf - TFt)).sum()) / (1 + NDRAW))
    print(f"set level: TF {TFf}/{TFt} of {len(iT)} vs null median {SL['null_first_median']:.0f}/{SL['null_target_median']:.0f} (97.5 % {SL['null_first_hi']:.0f}), p first {SL['p_first']:.4f}, p net {SL['p_net']:.4f}")
    PT, LO = [], []
    for t in TFS:
        s_ = np.array(slot[t], float); rate = np.where(s_[:, 2] > 0, s_[:, 0] / np.maximum(s_[:, 2], 1), np.nan); fin = np.isfinite(rate); tr = tf_f[t] / tf_n[t]
        PT.append(dict(hq=hq, TF=t, TF_pairs=tf_n[t], TF_first=tf_f[t], TF_target=tf_r[t], null_first_median=np.median(s_[:, 0]), null_first_hi=np.percentile(s_[:, 0], 97.5),
                       D=tr - np.nanmean(rate), p_TF=(1 + (s_[:, 0] >= tf_f[t]).sum()) / (1 + NDRAW), p_TF_rate=(1 + (rate[fin] >= tr).sum()) / (1 + fin.sum()), draws_with_pairs=int(fin.sum())))
        nf_ = nf - np.array([s[0] for s in slot[t]]); LO.append(dict(hq=hq, left_out=t, TF_first=TFf - tf_f[t], null_first_median=np.median(nf_), p_first=(1 + (nf_ >= TFf - tf_f[t]).sum()) / (1 + NDRAW)))
    pt = pd.DataFrame(PT); D = pt.D.values; nz = D[D != 0]
    WS = dict(hq=hq, TFs=len(pt), D_pos=int((D > 0).sum()), sign_p=binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else np.nan,
              wilcoxon_p=wilcoxon(nz).pvalue if len(nz) > 5 else np.nan, TFs_p_le_0p05=int((pt.p_TF_rate <= 0.05).sum()), binom_p=binomtest(int((pt.p_TF_rate <= 0.05).sum()), len(pt), 0.05, alternative="greater").pvalue)
    pd.set_option("display.width", 220); print(pt.round(4).to_string(index=False)); print(WS); print(pd.DataFrame(LO).round(4).to_string(index=False))
    pd.DataFrame([SL]).to_csv(f"{OUT}/set_level.csv", index=False); pt.to_csv(f"{OUT}/per_tf.csv", index=False); pd.DataFrame([WS]).to_csv(f"{OUT}/widespread.csv", index=False)
    pd.DataFrame(LO).to_csv(f"{OUT}/leave_one_out.csv", index=False); print("wrote", OUT)
