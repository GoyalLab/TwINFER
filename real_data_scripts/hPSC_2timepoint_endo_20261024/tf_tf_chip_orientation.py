#!/usr/bin/env python3
"""ChIP-oriented TF -> TF edges: does each method put the binding TF first? TwINFER vs GRNBoost2 (pooled / 0 h / 15 h fits). NOT FINAL.
[2026-11-23, user: "known TF->TF ChIP edges between lineage TFs - check this too"]
Edges   : ChIP-Atlas candidates of endo2 at 15 h (yscher recipe; relevant = candidates_endo2_T15_relevant.tsv, anycell = yscher's
          candidates_endo2_T15_all_anycell_std.tsv, read only). Both genes Lambert TFs in the pipeline universe, x != y.
          ONE-WAY = x binds y, y does not bind x although y is itself profiled (y is a regulator somewhere in the file) -> oriented x -> y.
          Two-way pairs and pairs whose target has no ChIP data are not used (no orientation).
TwINFER : rule (a) L exactly as the pipeline (L_calls of random_standins_L_grnboost2.py; new package: twins-only h / C_0h, heritable at 0 h, HQ 0.10 / 0.05);
          rho_15h = Stage I rho at 15 h with singletons (sign of z_L); Stage I = |z_rho_15h| >= z* of that list's TF set (relevant 2.767, anycell 3.0522).
          Score dz = z_L_fw - z_L_rv (ChIP direction minus reverse); calls: BH within the subset (both directions), first = ChIP direction.
GRNBoost2: d = s(x -> y) - s(y -> x) for the ALL / T0-only / T15-only fits (s = importance / target's total); unlinked = 0.
Subsets : all one-way edges; Stage I; 'lineage' = both TFs heritable at 0 h (HQ); Stage I & lineage; heritability cells and "balanced 1:1" (the two discordant
          cells weighted equally).
Metrics : % ChIP-first among nonzero scores (one-sided sign test), orientation AUROC (each pair + its reverse with -score; 0.5 = chance) and AUPRC x base (0.5);
          regulator cluster bootstrap (NB draws over binding TFs) of AUROC(TwINFER) - AUROC(GRNBoost2 ALL).
Output  : analysis_data/hpsc_cross_correlation/comparison/tf_tf_chip_20261123/{pairs_<list>.csv.gz, summary.csv}
env     : LISTS (default relevant,anycell), NB (500), TEST=1 (first 3 binding TFs only; folder _test)
"""
import functools, inspect, json, os, sys
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    LISTS, NB, TEST_ = os.environ.get("LISTS", "relevant,anycell").split(","), int(os.environ.get("NB", "500")), os.environ.get("TEST") == "1"
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX"): os.environ.pop(k_, None)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_czs.clone_twin_stats_matrix).parameters:
        _czs.clone_twin_stats_matrix = functools.partial(_czs.clone_twin_stats_matrix, variance="package", include_singletons=True); print("pinned: variance=package, include_singletons=True", flush=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics"); assert "# 3. TF set and checks" in src[:cut]
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, use, hh, her (414), Z0, Z1, M, L_calls, LAMBERT, YS, P, N ...
    from scipy.stats import norm, binomtest
    from sklearn.metrics import roc_auc_score, average_precision_score
    from twinfer.inference.covariance_decomposition_z_scores import benjamini_hochberg as bh_
    TEST = TEST_; OUT = f"{N}/comparison/tf_tf_chip_20261123{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True); HQS = (0.10, 0.05); rng = np.random.default_rng(20261123)
    CTS_TW = functools.partial(_ORIG, variance="package", include_singletons=False); CTS_S1 = functools.partial(_ORIG, variance="package", include_singletons=True)
    hv = np.zeros(len(use))
    for a in range(0, len(use), 1000): hv[a:a + 1000] = CTS_TW(X["T0"][:, a:a + 1000].astype(float), X["T0"][:, :1].astype(float), CL["T0"], keys=["h_x"])["h_x"].ravel()
    v_ = pd.Series(CL["T0"]).value_counts(); n2_ = v_[v_ >= 2].to_numpy(float); sxx_ = np.sqrt((1 / (n2_ * (n2_ - 1) / 2)).sum()) / len(n2_)
    hh = {"T0": pd.Series(hv, index=use)}; qh = pd.Series(bh_(norm.sf(hv / sxx_)), index=use); HSET = {hq: set(use[qh.values <= hq]) for hq in HQS}
    P("[newpkg] heritable", {hq: len(s) for hq, s in HSET.items()}); assert {hq: len(s) for hq, s in HSET.items()} == {0.10: 628, 0.05: 431}
    clone_twin_stats_matrix = CTS_TW
    TFu = {g for g in use if g.upper() in LAMBERT}; ZSTAR = {"relevant": 2.7669, "anycell": 3.0522}
    FILES = {"relevant": f"{N.replace('hpsc_cross_correlation', 'chip_candidates_yscher_recipe')}/candidates_endo2_T15_relevant.tsv",
             "anycell": f"{YS}/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv"}
    G = {}
    for fit in ("ALL", "T0", "T15"):
        Zg = np.load(f"{N}/other_methods/grnboost2/importance_{fit}.npz", allow_pickle=True); G[fit] = (pd.Series(np.arange(len(Zg["genes"])), index=list(Zg["genes"])), Zg["importance"].astype(np.float32)); del Zg

    def grn_d(D, fit):
        gi, I = G[fit]; ok = D.x.isin(gi.index).values & D.y.isin(gi.index).values; out = np.zeros(len(D)); tot = I.sum(0).astype(float); tot[tot == 0] = 1
        ix, iy = gi[D.x[ok]].values, gi[D.y[ok]].values; out[ok] = I[ix, iy] / tot[iy] - I[iy, ix] / tot[ix]; return out

    def bh(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q

    def orient(sc, w=None):
        sc = np.nan_to_num(np.asarray(sc, float))
        if len(sc) == 0: return np.nan, np.nan
        y = np.r_[np.ones(len(sc)), np.zeros(len(sc))]; v = np.r_[sc, -sc]; ww = None if w is None else np.r_[w, w]
        return roc_auc_score(y, v, sample_weight=ww), average_precision_score(y, v, sample_weight=ww) / 0.5

    srows = []
    for LIST in LISTS:
        E = pd.read_csv(FILES[LIST], sep="\t", header=None, names=["x", "y"], dtype=str); prof = set(E.x)
        T = E[E.x.isin(TFu) & E.y.isin(TFu) & (E.x != E.y)].drop_duplicates(); S = set(zip(T.x, T.y))
        rev = np.array([(y, x) in S for x, y in zip(T.x, T.y)]); D0 = T[~rev & T.y.isin(prof).values].sort_values(["x", "y"]).reset_index(drop=True)
        if TEST: D0 = D0[D0.x.isin(sorted(D0.x.unique())[:3])].reset_index(drop=True)
        P(f"[{LIST}] TF->TF edges {len(T)}, one-way with profiled target {len(D0)} ({D0.x.nunique()} binding TFs), two-way pairs {int(rev.sum()) // 2}")
        r15, z15 = np.empty(len(D0)), np.empty(len(D0))
        for x_, ix_ in D0.groupby("x").indices.items():
            S_ = CTS_S1(X["T15"][:, [uix[x_]]].astype(float), X["T15"][:, uix[D0.y.values[ix_]].values].astype(float), CL["T15"], keys=["rho", "z_rho"]); r15[ix_], z15[ix_] = S_["rho"].ravel(), S_["z_rho"].ravel()
        D0["rho_15h"], D0["z_rho_15h"] = r15, z15; D0["stage1"] = np.abs(z15) >= ZSTAR[LIST]
        for fit in G: D0[f"grn_d_{fit}"] = grn_d(D0, fit)
        for hq in HQS:
            globals()["her"] = HSET[hq]; Qn = L_calls(D0[["x", "y", "rho_15h"]].copy())
            for c_ in ("heritable_x", "heritable_y", "z_L_fw", "z_L_rv"): D0[f"{c_}_hq{hq}"] = Qn[c_].values
            D0[f"dz_hq{hq}"] = D0[f"z_L_fw_hq{hq}"] - D0[f"z_L_rv_hq{hq}"]
        D0.to_csv(f"{OUT}/pairs_{LIST}.csv.gz", index=False, compression="gzip")
        for hq in HQS:
            hx, hy = D0[f"heritable_x_hq{hq}"].values, D0[f"heritable_y_hq{hq}"].values; st = D0.stage1.values
            SUBS = {"all one-way": np.ones(len(D0), bool), "Stage I": st, "lineage (both heritable)": hx & hy, "Stage I & lineage": st & hx & hy,
                    "TF h / target not": hx & ~hy, "TF not / target h": ~hx & hy, "neither heritable": ~hx & ~hy}
            SC = {"TwINFER dz": D0[f"dz_hq{hq}"].values, "GRNBoost2 ALL": D0.grn_d_ALL.values, "GRNBoost2 T0": D0.grn_d_T0.values, "GRNBoost2 T15": D0.grn_d_T15.values}
            for sub, m in list(SUBS.items()) + [("balanced 1:1 (discordant cells)", None)]:
                if m is None:
                    mA, mB = hx & ~hy, ~hx & hy; idx = np.r_[np.flatnonzero(mA), np.flatnonzero(mB)]; w = np.r_[np.full(mA.sum(), 1 / max(mA.sum(), 1)), np.full(mB.sum(), 1 / max(mB.sum(), 1))]
                else: idx = np.flatnonzero(m); w = None
                if len(idx) == 0: continue
                r = dict(list=LIST, hq=hq, subset=sub, pairs=len(idx), binding_TFs=D0.x.values[idx].size and len(set(D0.x.values[idx])))
                for nm, v in SC.items():
                    vv = np.nan_to_num(v[idx]); k, n = int((vv > 0).sum()), int((vv != 0).sum()); au, ap = orient(vv, w)
                    r.update({f"{nm}: % ChIP first": 100 * k / n if n else np.nan, f"{nm}: nonzero": n, f"{nm}: sign p": binomtest(k, n, 0.5, alternative="greater").pvalue if n else np.nan,
                              f"{nm}: AUROC": au, f"{nm}: AUPRC x base": ap})
                zf, zr = np.nan_to_num(D0[f"z_L_fw_hq{hq}"].values[idx]), np.nan_to_num(D0[f"z_L_rv_hq{hq}"].values[idx]); n_ = len(idx)
                q = bh(2 * norm.sf(np.abs(np.r_[zf, zr]))); pf, pr = (q[:n_] <= .05) & (zf > 0), (q[n_:] <= .05) & (zr > 0)
                r["TwINFER calls ChIP-first / reverse (BH in subset)"] = f"{int((pf & ~pr).sum())}/{int((pr & ~pf).sum())}"
                if len(idx) >= 20 and NB > 0:   # regulator cluster bootstrap of AUROC(TwINFER) - AUROC(GRNBoost2 ALL)
                    regs = D0.x.values[idx]; u, inv = np.unique(regs, return_inverse=True); dl = []
                    for _ in range(NB):
                        cw = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv].astype(float); ww = cw if w is None else cw * w
                        if ww.sum() == 0: continue
                        dl.append(orient(SC["TwINFER dz"][idx], ww)[0] - orient(SC["GRNBoost2 ALL"][idx], ww)[0])
                    dl = np.array(dl); r.update({"AUROC TwINFER - GRN ALL": r["TwINFER dz: AUROC"] - r["GRNBoost2 ALL: AUROC"], "diff lo": np.percentile(dl, 2.5), "diff hi": np.percentile(dl, 97.5),
                                                  "diff p (2-sided)": max(2 * min((dl <= 0).mean(), (dl >= 0).mean()), 1 / (len(dl) + 1))})
                srows.append(r)
                P(f"[{LIST}] HQ {hq} {sub:32s} pairs {len(idx):6d} | AUROC TwINFER {r['TwINFER dz: AUROC']:.3f}  GRN ALL {r['GRNBoost2 ALL: AUROC']:.3f}  T0 {r['GRNBoost2 T0: AUROC']:.3f}  T15 {r['GRNBoost2 T15: AUROC']:.3f}"
                  f" | % ChIP first TwINFER {r['TwINFER dz: % ChIP first']:.1f} GRN {r['GRNBoost2 ALL: % ChIP first']:.1f} | calls {r['TwINFER calls ChIP-first / reverse (BH in subset)']}"
                  + (f" | diff {r['AUROC TwINFER - GRN ALL']:+.3f} [{r['diff lo']:+.3f}, {r['diff hi']:+.3f}] p {r['diff p (2-sided)']:.3f}" if "diff lo" in r else ""))
    pd.DataFrame(srows).to_csv(f"{OUT}/summary.csv", index=False)
    json.dump(dict(LISTS=LISTS, NB=NB, HQS=HQS, zstar=ZSTAR, seed=20261123, test=TEST), open(f"{OUT}/settings.json", "w"), indent=1); P("wrote", OUT)
