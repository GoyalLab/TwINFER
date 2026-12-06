#!/usr/bin/env python3
"""Matched stand-in null (1,000 draws) for the TF-first lean, TwINFER (h-filtered) and GRNBoost2 (no h filter), same stand-in genes for both. NOT FINAL. [2026-11-22, user]
User: "I want a good null for twinfer and grnboost2"; GRNBoost2's null matched on h too ("yes": matching the NULL on h gives GRNBoost2 no input and filters
      none of its pairs, it only stops 'heritable regulator first' from counting as TF-specific). Looser h cutoff q <= 0.1 ("so we have more genes").
TF sets  : the no-h relevant TF set (relevant_allstandins_repairing_noh, Stage I 15 h, 19,898 pairs, 86 TFs).
           TwINFER : TF and target heritable at q <= HQ (HQ = 0.1 -> 10 TFs / 1,243 pairs; 0.05 -> 7 / 720 = the _v2 h-filtered set).
           GRNBoost2: every pair (no h filter).
Pool     : as random_standins_L_grnboost2.py = non-TF genes detected >= 5 % at 0 h and 15 h, not on exclusion list B, minus MT-, MALAT1, XACT, NEAT1, XIST, TSIX,
           RPL23AP7; never one of that TF's own targets.
Matching : per TF t, the K = 30 nearest pool genes (Euclidean on pool-standardised features) with the SAME heritable status (q <= HQ) as t, on
           log mean CP10k at 0 h and 15 h, detection at 0 h and 15 h, change 15 h - 0 h (log mean), h at 0 h, and the stand-in's correlation with t's targets:
           log1p(# of t's targets passing Stage I with the gene), log1p(# of t's HERITABLE targets passing).
Pairs    : stand-in g of t x (t's own targets that pass Stage I with g: |z_rho 15 h| >= z*, z* = the TF set's BH cut) -> same targets, correlated like the TF
           pairs. TwINFER: only heritable g and heritable targets (as its TF set); GRNBoost2: all of them.
Scores   : TwINFER rule (a) L (k = C_0h / h0 for genes heritable at q <= HQ): % first (z_L_fw > z_L_rv); calls = BH over the set's pairs x 2 directions, q <= 0.05,
           first / target. GRNBoost2 all-gene fit importance_ALL.npz: d = s(x -> y) - s(y -> x); % first among d != 0.
Draws    : NDRAW = 1,000; each draw picks one of the K candidates per TF (uniform, each gene once per draw) -> a fake TF set of the same TFs; set statistics are
           recomputed with the same rule (BH redone per draw). Candidate pair statistics are computed once (BH is the only per-draw step).
Readouts : per method and HQ: TF value, null median [2.5, 97.5 %], enrichment (TF / null median), empirical p = (1 + # draws >= TF) / (1 + NDRAW);
           per TF: share of the TF vs the share of each of its K candidates (percentile) and D = TF share - median candidate share.
Checks   : sections 1-3 of random_standins_L_grnboost2.py run verbatim (414 heritable genes, TF set L reproduces tested_pairs incl. 36 / 3 calls); q <= 0.1 set
           = comparison/plots_20261120/h_distribution_plot_data.csv; recomputed TwINFER TF set at HQ equals the subset recomputation (33 / 7 at 0.05).
Package  : [2026-11-22, user: "rerun ... with the new package set up except for using singletons for z_rho. rerun for the TFs too"; "just the newest test"]
           sections 1-3 run with the OLD behaviour pinned (variance="package", include_singletons=True) only as validation (414 heritable, TF set 36 / 3).
           Then NEW package: h at 0 h and C_0h (rho_s) twins only (include_singletons=False, the new default); Stage I rho / z_rho at 15 h with singletons
           (include_singletons=True); heritable sets, k, L and calls of the TF set recomputed. variance="exact" only changes the SD of rho_Delta (not
           used here) and adds within-clone shuffles, so the values are computed with variance="package"; equality with the exact defaults is asserted
           on a block. rho_dag and the self terms are this script's own clone z (ranks over all labelled cells, m = 315 cross clones): unchanged.
           [user: "I want exact variance for z_rho_delta. not for stage I matrix"; "and also calculate and save z_rho_s"] z_rho_Delta and z_rho_s at 15 h,
           twins only, package defaults (variance="exact": within-clone shuffle p for n_eff < N_EFF_MIN), for every pair used (TF set + all candidate
           pairs) -> pairs_15h_twins_exact.csv.gz (all returned keys, prefix tw15_). Saved only: the null uses Stage I and L, not these.
           (was: pinned variance="package", include_singletons=True for everything.)
Output   : analysis_data/hpsc_cross_correlation/matched_null_20261122_newpkg[_test]/{all_pairs.csv.gz (every pair x every stat, 0 h + 15 h; filters = columns),
           h_new_vs_old.csv, candidates.csv, draws.csv,
           summary.csv, per_tf.csv, settings.json}
env      : NPART / PART ([2026-11-23] split of the per-pair stats: PART=0..NPART-1 writes parts/part_<i>_of_<NPART>.csv.gz, PART=combine merges and
           continues), TEST=1 (12 TFs, pool 1,500 genes incl. all heritable, K 10, 50 draws), NDRAW, K, LIST (relevant | anycell | nochip; [2026-11-23] output folder
           matched_null_20261122_newpkg_<LIST>; the relevant-list checks of sections 1-3 always run)
"""
import functools, inspect, json, os, sys, time
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    TEST_ = os.environ.get("TEST") == "1"
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX"): os.environ.pop(k_, None)   # sections 1-3 run in full (non-test) mode: the checks need the full TF set
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix   # [newpkg] unpinned package function
    if "include_singletons" in inspect.signature(_czs.clone_twin_stats_matrix).parameters:
        _czs.clone_twin_stats_matrix = functools.partial(_czs.clone_twin_stats_matrix, variance="package", include_singletons=True); print("pinned: variance=package, include_singletons=True", flush=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics"); assert "# 3. TF set and checks" in src[:cut]
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, use, hh, her (414), Z0, Z1, L_calls, stats, TF, Q, zstar, tgts, own, P, N ...
    from scipy.stats import norm
    from twinfer.inference.covariance_decomposition_z_scores import benjamini_hochberg as bh_
    TEST = TEST_; NDRAW = 50 if TEST else int(os.environ.get("NDRAW", "1000")); K = 10 if TEST else int(os.environ.get("K", "30")); HQS = (0.10, 0.05)
    # OUT = f"{N}/matched_null_20261122_newpkg{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(20261123)   # [2026-11-23 LIST]
    LIST = os.environ.get("LIST", "relevant")   # [2026-11-23, user: "can we use the all cell chipseq?"] relevant (default) | anycell | nochip
    # OUT = f"{N}/matched_null_20261122_newpkg{'' if LIST == 'relevant' else '_' + LIST}{'_test' if TEST else ''}{os.environ.get('OUTTAG', '')}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-23 OUTTAG]; rng = np.random.default_rng(20261123)   # [2026-11-23 RNGFIX: the OUTTAG edit put the rng reseed inside this comment -> split test drew a different pool; check 9947786 failed]
    OUT = f"{N}/matched_null_20261122_newpkg{'' if LIST == 'relevant' else '_' + LIST}{'_test' if TEST else ''}{os.environ.get('OUTTAG', '')}"; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(20261123)   # [2026-11-23 OUTTAG]
    assert (Q.call_L == "first leads").sum() == 36 and (Q.call_L == "target leads").sum() == 3   # validation on the relevant list (sections 1-3), whatever LIST is
    if LIST != "relevant":   # [LIST] TF set, its targets and its own Stage I cut z* from the no-h run of that list (Stage I z_rho with singletons = the run's)
        _T = pd.read_csv(f"{N}/{LIST}_allstandins_repairing_noh/tested_pairs.csv.gz", usecols=["set", "x", "y", "rho_15h", "z_rho_15h"], low_memory=False)
        TF = _T[_T.set == "TF with its target"].reset_index(drop=True); zstar = TF.z_rho_15h.abs().min(); own = TF.groupby("x").y.apply(set).to_dict(); del _T
        assert set(TF.y) <= set(tgts) and set(TF.x) <= set(uix.index); P(f"[LIST] {LIST}: TF set {len(TF)} pairs, {TF.x.nunique()} TFs, z* = {zstar:.4f}")
    # heritable sets at each HQ (same p values as the 414; checked against the h table)
    v_ = pd.Series(CL["T0"]).value_counts(); n2_ = v_[v_ >= 2].to_numpy(float); sxx_ = np.sqrt((1 / (n2_ * (n2_ - 1) / 2)).sum()) / len(n2_)
    qh = pd.Series(bh_(norm.sf(hh["T0"].values / sxx_)), index=use); HSET = {hq: set(use[qh.values <= hq]) for hq in HQS}; assert HSET[0.05] == her
    Ht = pd.read_csv(f"{N}/comparison/plots_20261120/h_distribution_plot_data.csv", index_col="gene")
    for hq in HQS: assert HSET[hq] == set(Ht.index[Ht.q_bh <= hq]), hq
    P("heritable sets", {hq: len(s) for hq, s in HSET.items()})
    her414 = her
    # [newpkg] ---------------------------------------------------------------------------------------------------------------
    CTS_TW = functools.partial(_ORIG, variance="package", include_singletons=False); CTS_S1 = functools.partial(_ORIG, variance="package", include_singletons=True)
    _b, _c = uix[TF.x.unique()[:5]].values, uix[TF.y.unique()[:200]].values
    for t_ in ("T0", "T15"):
        a1 = _ORIG(X[t_][:, _b].astype(float), X[t_][:, _c].astype(float), CL[t_], keys=["h_x", "h_y", "rho_s"]); a2 = CTS_TW(X[t_][:, _b].astype(float), X[t_][:, _c].astype(float), CL[t_], keys=["h_x", "h_y", "rho_s"])
        b1 = _ORIG(X[t_][:, _b].astype(float), X[t_][:, _c].astype(float), CL[t_], include_singletons=True, keys=["rho", "z_rho"]); b2 = CTS_S1(X[t_][:, _b].astype(float), X[t_][:, _c].astype(float), CL[t_], keys=["rho", "z_rho"])
        for k_ in a1: assert np.allclose(a1[k_], a2[k_], equal_nan=True, rtol=0, atol=1e-12), ("twins-only", t_, k_)
        for k_ in b1: assert np.allclose(b1[k_], b2[k_], equal_nan=True, rtol=0, atol=1e-12), ("with singletons", t_, k_)
    P("check: variance='package' equals the exact defaults for h, rho_s (twins only) and rho, z_rho (with singletons)")
    hv = np.zeros(len(use))
    for a in range(0, len(use), 1000): hv[a:a + 1000] = CTS_TW(X["T0"][:, a:a + 1000].astype(float), X["T0"][:, :1].astype(float), CL["T0"], keys=["h_x"])["h_x"].ravel()
    hh_old, hh = hh, {"T0": pd.Series(hv, index=use)}; qh_old = qh
    qh = pd.Series(bh_(norm.sf(hh["T0"].values / sxx_)), index=use); HSET = {hq: set(use[qh.values <= hq]) for hq in HQS}
    pd.DataFrame({"h0_new": hh["T0"], "q_new": qh, "h0_old": hh_old["T0"], "q_old": qh_old}).rename_axis("gene").to_csv(f"{OUT}/h_new_vs_old.csv")
    P("[newpkg] heritable sets (twins-only h)", {hq: len(v) for hq, v in HSET.items()}, "| old", {hq: int((qh_old <= hq).sum()) for hq in HQS})
    clone_twin_stats_matrix = CTS_TW   # stats() (C_0h in L_calls) -> twins only
    # TF set: Stage I rho / z_rho at 15 h with singletons must equal the run's (so the TF pairs and z* are unchanged)
    _r, _z = np.empty(len(TF)), np.empty(len(TF))
    for x_, ix_ in TF.groupby("x").indices.items():
        S_ = CTS_S1(X["T15"][:, [uix[x_]]].astype(float), X["T15"][:, uix[TF.y.values[ix_]].values].astype(float), CL["T15"], keys=["rho", "z_rho"]); _r[ix_], _z[ix_] = S_["rho"].ravel(), S_["z_rho"].ravel()
    assert np.allclose(_r, TF.rho_15h, atol=1e-9) and np.allclose(_z, TF.z_rho_15h, atol=1e-6), "Stage I of the TF set differs"
    P("check: TF set Stage I rho / z_rho (with singletons) reproduce the run; max |dz|", float(np.abs(_z - TF.z_rho_15h).max()))
    # ------------------------------------------------------------------------------------------------------------------------
    TFS = list(TF.groupby("x").size().sort_values(ascending=False).index)
    pool = np.array([g for g in tgts if not STANDIN_EXCL(g)])
    if TEST:
        # TFS = [t for t in TFS if t in HSET[0.10]] + [t for t in TFS if t not in HSET[0.10]][:12 - sum(t in HSET[0.10] for t in TFS)]
        # [2026-11-23 replaced: with > 12 heritable TFs (anycell: 24) the slice went negative and kept almost every TF] at most 8 heritable + 4 other TFs
        TFS = [t for t in TFS if t in HSET[0.10]][:8] + [t for t in TFS if t not in HSET[0.10]][:4]
        ph_ = np.isin(pool, list(HSET[0.10])); pool = np.r_[pool[ph_], rng.choice(pool[~ph_], 1500 - ph_.sum(), replace=False)]
    TFset = TF[TF.x.isin(TFS)].reset_index(drop=True); assert set(TFset.y) <= set(tgts)

    # 4. Stage I of every pool gene against the targets of the TF set (as random_standins_L_grnboost2.py section 4, restricted to the TF set's targets)
    ty = np.array(sorted(set(TFset.y))); yi_all = uix[ty].values; RHO = np.empty((len(pool), len(ty)), np.float32); ZR = np.empty_like(RHO)
    for a in range(0, len(pool), 25):
        S = CTS_S1(X["T15"][:, uix[pool[a:a + 25]].values].astype(float), X["T15"][:, yi_all].astype(float), CL["T15"], chunk_y=1000, keys=["rho", "z_rho"])
        RHO[a:a + 25], ZR[a:a + 25] = S["rho"], S["z_rho"]
        if a % 1000 == 0: P(f"  Stage I matrix {a}/{len(pool)}")
    tpos = pd.Series(np.arange(len(ty)), index=ty); ppos = pd.Series(np.arange(len(pool)), index=pool)
    for i, g in enumerate(pool):
        if g in tpos.index: ZR[i, tpos[g]] = 0   # no self pair
    PASS = np.abs(ZR) >= zstar; P("Stage I done; pool", len(pool), "targets", len(ty))

    # features (pool-standardised)
    lm = {t: np.log1p(X[t].mean(0)) for t in ("T0", "T15")}
    F = pd.DataFrame({"lmean0": lm["T0"], "lmean15": lm["T15"], "det0": det["T0"][use].values, "det15": det["T15"][use].values, "change": lm["T15"] - lm["T0"], "h0": hh["T0"].values}, index=use)
    Fp = F.loc[pool]; mu, sd = Fp.mean(), Fp.std().replace(0, 1); Fz = (Fp - mu) / sd

    # candidates per (HQ, TF): same h status at HQ, not a target of t, K nearest
    crow = []
    for hq in HQS:
        hs = HSET[hq]; PH = np.isin(pool, list(hs))
        for t in TFS:
            yt = np.array(sorted(own[t])); jt = tpos[yt].values; jth = jt[np.isin(yt, list(hs))]
            npass, npass_h = PASS[:, jt].sum(1), PASS[:, jth].sum(1)
            ft = (F.loc[t] - mu) / sd; tf_pass, tf_pass_h = len(jt), len(jth)   # every TF pair passed Stage I
            Dm = ((Fz - ft) ** 2).sum(1).values + ((np.log1p(npass) - np.log1p(tf_pass)) / max(np.log1p(npass).std(), 1e-9)) ** 2 + ((np.log1p(npass_h) - np.log1p(tf_pass_h)) / max(np.log1p(npass_h).std(), 1e-9)) ** 2
            ok = (PH == (t in hs)) & ~np.isin(pool, yt) & (pool != t); Dm = np.where(ok, Dm, np.inf); ci = np.argsort(Dm)[:K]; assert np.isfinite(Dm[ci]).all(), (hq, t, "fewer than K candidates")
            for r_, i in enumerate(ci):
                crow.append(dict(hq=hq, TF=t, TF_heritable=t in hs, rank=r_, cand=pool[i], cand_heritable=bool(PH[i]), dist=float(Dm[i]), cand_pass=int(npass[i]), TF_pass=tf_pass,
                                 cand_pass_h=int(npass_h[i]), TF_pass_h=tf_pass_h, **{f"cand_{c}": float(Fp.iloc[i][c]) for c in F.columns}, **{f"TF_{c}": float(F.loc[t][c]) for c in F.columns}))
    CAND = pd.DataFrame(crow); CAND.to_csv(f"{OUT}/candidates.csv", index=False); P("candidates", len(CAND))

    # [2026-11-22 save-all replaced the block below (kept commented): user "save everything so that I can add filters as and when needed"; "I also want the numbers at t0"]
    # # candidate pairs (computed once)
    # Z_ = np.load(f"{N}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True); GG = list(Z_["genes"]); I = Z_["importance"].astype(np.float32); del Z_
    # tot = I.sum(0); tot[tot == 0] = 1; gi = pd.Series(np.arange(len(GG)), index=GG)

    # def dgrn(D):
    #     ok_ = D.x.isin(gi.index) & D.y.isin(gi.index); d = np.full(len(D), np.nan); ix, iy = gi[D.x[ok_]].values, gi[D.y[ok_]].values
    #     d[ok_.values] = I[ix, iy] / tot[iy] - I[iy, ix] / tot[ix]; return d

    # def pairs_of(g, t, hs=None):
    #     yt = np.array(sorted(own[t])); yt = yt[yt != g]
    #     if hs is not None: yt = yt[np.isin(yt, list(hs))]
    #     j = tpos[yt].values; i = ppos[g]; m = PASS[i, j]; return pd.DataFrame({"x": g, "y": yt[m], "rho_15h": RHO[i, j[m]].astype(float), "replaces_TF": t})

    # # GRNBoost2: all TFs, all targets, candidates of HQ = 0.10 (h status matched at 0.10; h0 continuous) and of 0.05 (both written)
    # GP = []
    # for hq in HQS:
    #     for (t, g), _ in CAND[CAND.hq == hq].groupby(["TF", "cand"]): GP.append(pairs_of(g, t).assign(hq=hq))
    # GP = pd.concat(GP, ignore_index=True); GP["d"] = dgrn(GP); GP.to_csv(f"{OUT}/cand_pairs_grn.csv.gz", index=False, compression="gzip")
    # TFset["d"] = dgrn(TFset); P("GRN candidate pairs", len(GP))

    # # [newpkg] exact z_rho_Delta / z_rho_s at 15 h, twins only (new package defaults), every pair used; saved, not used by the null
    # CTS_EX = functools.partial(_ORIG, include_singletons=False); assert _czs.DEFAULT_VARIANCE == "exact"
    # U_ = pd.concat([TFset[["x", "y"]], GP[["x", "y"]]]).drop_duplicates().reset_index(drop=True); ex = {}
    # for x_, ix_ in U_.groupby("x").indices.items():
    #     S_ = CTS_EX(X["T15"][:, [uix[x_]]].astype(float), X["T15"][:, uix[U_.y.values[ix_]].values].astype(float), CL["T15"])
    #     for k_, v_ in S_.items(): ex.setdefault(k_, np.full(len(U_), np.nan))[ix_] = np.asarray(v_, float).ravel()
    # EX = U_.assign(**{f"tw15_{k_}": v_ for k_, v_ in ex.items()}); EX.to_csv(f"{OUT}/pairs_15h_twins_exact.csv.gz", index=False, compression="gzip")
    # P("[newpkg] exact 15 h twins-only stats saved for", len(EX), "pairs; keys", sorted(ex), "| pairs with n_eff <", _czs.N_EFF_MIN, ":", int((EX.tw15_n_eff < _czs.N_EFF_MIN).sum()))

    # # TwINFER: heritable TFs, heritable targets, L with k from HQ
    # def L_z(D, hs):   # L_calls with the HQ heritable set (z only; BH is done per set below)
    #     globals()["her"] = hs
    #     try: return L_calls(D)
    #     finally: globals()["her"] = her414

    # def calls(zf, zr):
    #     n = len(zf); q = bh_(np.nan_to_num(2 * norm.sf(np.abs(np.r_[zf, zr])), nan=1)); pf, pr = (q[:n] <= .05) & (zf > 0), (q[n:] <= .05) & (zr > 0)
    #     return int((pf & ~pr).sum()), int((pr & ~pf).sum())

    # TWP, TWTF = {}, {}
    # for hq in HQS:
    #     hs = HSET[hq]; T_ = TFset[TFset.x.isin(hs) & TFset.y.isin(hs)][["x", "y", "rho_15h"]].reset_index(drop=True); T_ = L_z(T_, hs); TWTF[hq] = T_
    #     A = [pairs_of(g, t, hs) for (t, g), _ in CAND[(CAND.hq == hq) & CAND.TF_heritable].groupby(["TF", "cand"])]
    #     A = L_z(pd.concat(A, ignore_index=True), hs); A["hq"] = hq; TWP[hq] = A; A.to_csv(f"{OUT}/cand_pairs_twinfer_hq{hq}.csv.gz", index=False, compression="gzip")
    #     P(f"TwINFER HQ {hq}: TF set pairs {len(T_)} TFs {T_.x.nunique()} calls (first, target) {calls(T_.z_L_fw.values, T_.z_L_rv.values)}; candidate pairs {len(A)}")
    # # assert calls(TWTF[0.05].z_L_fw.values, TWTF[0.05].z_L_rv.values) == (33, 7) and len(TWTF[0.05]) == 720, "HQ 0.05 TF set differs from the _v2 h-filtered set"   # [newpkg: old-package values]
    # # assert len(TWTF[0.10]) == 1243 and calls(TWTF[0.10].z_L_fw.values, TWTF[0.10].z_L_rv.values) == (31, 11), "HQ 0.10 TF set differs from the subset recomputation"
    # for hq in HQS: TWTF[hq].to_csv(f"{OUT}/tf_set_twinfer_hq{hq}.csv", index=False)
    # P("[newpkg] TwINFER TF set (old package: HQ 0.05 720 pairs 33 / 7, HQ 0.10 1,243 pairs 31 / 11):", {hq: (len(v), v.x.nunique(), calls(v.z_L_fw.values, v.z_L_rv.values)) for hq, v in TWTF.items()})

    # [save-all] ONE pair table: TF set + every candidate x ALL of its TF's targets (no Stage I / h filter). Filters are columns; the null below applies
    # pass_stage1_15h (both methods) and heritable x and y at HQ (TwINFER). Stats per (x, y), at 0 h and 15 h:
    #   s0_* / s15_* : new package, include_singletons=True, variance="package" (Stage I style; rho / z_rho as the run's Stage I)
    #   tw0_* / tw15_*: new package defaults = twins only, variance="exact" (rho_s, z_rho_s, rho_Delta, z_rho_Delta, n_eff, p_rho_Delta, B_rho_Delta, h, ...)
    #   h0_x / h0_y (twins only), q_h0_x / q_h0_y (BH q of the h test), rho_dag_fw / rv, self_x / self_y, C_0h = tw0_rho_s, L / z_L per HQ, GRNBoost2 s / d
    Z_ = np.load(f"{N}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True); GG = list(Z_["genes"]); I = Z_["importance"].astype(np.float32); del Z_
    tot = I.sum(0); tot[tot == 0] = 1; gi = pd.Series(np.arange(len(GG)), index=GG)
    CTS_EX = functools.partial(_ORIG, include_singletons=False); assert _czs.DEFAULT_VARIANCE == "exact"
    parts = [TFset[["x", "y"]].assign(replaces_TF=TFset.x.values, set="TF with its target")]
    for (t, g), _ in CAND.groupby(["TF", "cand"]):
        yt = np.array(sorted(own[t])); yt = yt[yt != g]; parts.append(pd.DataFrame({"x": g, "y": yt, "replaces_TF": t, "set": "candidate"}))
    ALL = pd.concat(parts, ignore_index=True)
    for hq in HQS:
        rk = CAND[CAND.hq == hq].set_index(["TF", "cand"])["rank"]; ALL[f"cand_rank_hq{hq}"] = rk.reindex(pd.MultiIndex.from_arrays([ALL.replaces_TF, ALL.x])).values
        ALL[f"cand_hq{hq}"] = (ALL.set == "candidate") & ALL[f"cand_rank_hq{hq}"].notna()
    U = ALL[["x", "y"]].drop_duplicates().reset_index(drop=True); P("[save-all] pair table", len(ALL), "rows,", len(U), "unique (x, y)")

    def per_x(fn, t_, pre):
        out = {}
        for x_, ix_ in U.groupby("x").indices.items():
            S_ = fn(X[t_][:, [uix[x_]]].astype(float), X[t_][:, uix[U.y.values[ix_]].values].astype(float), CL[t_])
            for k_, v_ in S_.items(): out.setdefault(f"{pre}{k_}", np.full(len(U), np.nan))[ix_] = np.asarray(v_, float).ravel()
        P(f"  {pre}* done ({len(out)} keys)"); return out

    # [2026-11-23, user: "can you split the full job into 3 4h tasks?"] NPART > 1: PART=<i> computes the per-pair stats for part i of the regulators (cut by
    # cumulative pair count, sorted x) and exits; PART=combine loads all parts (asserting they cover U exactly once) and continues. NPART=1 (default) = as before.
    STATS = ((CTS_S1, "T15", "s15_"), (CTS_S1, "T0", "s0_"), (CTS_EX, "T15", "tw15_"), (CTS_EX, "T0", "tw0_"))
    NPART, PART = int(os.environ.get("NPART", "1")), os.environ.get("PART", "")
    if NPART == 1:
        # for fn_, t_, pre_ in ((CTS_S1, "T15", "s15_"), (CTS_S1, "T0", "s0_"), (CTS_EX, "T15", "tw15_"), (CTS_EX, "T0", "tw0_")):   # [NPART: same loop, STATS]
        for fn_, t_, pre_ in STATS:
            for k_, v_ in per_x(fn_, t_, pre_).items(): U[k_] = v_
    else:
        PDIR = f"{OUT}/parts"; os.makedirs(PDIR, exist_ok=True)
        nx_ = U.groupby("x").size().sort_index(); cut_ = np.searchsorted(np.cumsum(nx_.values), np.arange(1, NPART) * len(U) / NPART)
        XPART = [set(v) for v in np.split(nx_.index.values, cut_)]; assert sum(len(v) for v in XPART) == len(nx_)
        if PART != "combine":
            pi = int(PART); U = U[U.x.isin(XPART[pi])].reset_index(drop=True); P(f"[NPART] part {pi}/{NPART}: {len(XPART[pi])} regulators, {len(U)} pairs")
            for fn_, t_, pre_ in STATS:
                for k_, v_ in per_x(fn_, t_, pre_).items(): U[k_] = v_
            U.to_csv(f"{PDIR}/part_{pi}_of_{NPART}.csv.gz", index=False, compression="gzip"); P("[NPART] wrote", f"{PDIR}/part_{pi}_of_{NPART}.csv.gz", U.shape); sys.exit(0)
        PP_ = pd.concat([pd.read_csv(f"{PDIR}/part_{i}_of_{NPART}.csv.gz", float_precision="round_trip") for i in range(NPART)], ignore_index=True)
        assert len(PP_) == len(U) and not PP_.duplicated(["x", "y"]).any() and set(map(tuple, PP_[["x", "y"]].values)) == set(map(tuple, U[["x", "y"]].values)), "parts do not cover the pair table"
        U = U.merge(PP_, on=["x", "y"], how="left", validate="one_to_one"); P(f"[NPART] combined {NPART} parts: {U.shape}"); del PP_
    U["h0_x"], U["h0_y"] = hh["T0"][U.x].values, hh["T0"][U.y].values; U["q_h0_x"], U["q_h0_y"] = qh[U.x].values, qh[U.y].values
    rf, rr, sx_, sy_ = (np.empty(len(U)) for _ in range(4))
    for a in range(0, len(U), 100_000):   # chunks: Z0[:, xi] of every pair at once would be m x pairs
        xi, yi = uix[U.x.values[a:a + 100_000]].values, uix[U.y.values[a:a + 100_000]].values
        rf[a:a + 100_000], rr[a:a + 100_000] = (Z0[:, xi] * Z1[:, yi]).mean(0), (Z0[:, yi] * Z1[:, xi]).mean(0)
        sx_[a:a + 100_000], sy_[a:a + 100_000] = (Z0[:, xi] * Z1[:, xi]).mean(0), (Z0[:, yi] * Z1[:, yi]).mean(0)
    U["rho_dag_fw"], U["rho_dag_rv"], U["self_x"], U["self_y"], U["C_0h"] = rf, rr, sx_, sy_, U.tw0_rho_s.values
    # U["pass_stage1_15h"] = np.abs(U.s15_z_rho) >= zstar   # [2026-11-23 ZSTARTOL: the pair that defines z* (anycell GATAD2B-CCDC71L) recomputes 1e-12 below z* -> failed the TF-set check (combine 9949247)]
    U["pass_stage1_15h"] = np.abs(U.s15_z_rho) >= zstar - 1e-9
    ok_ = (U.x.isin(gi.index) & U.y.isin(gi.index)).values; ix_g, iy_g = gi[U.x[ok_]].values, gi[U.y[ok_]].values
    sf_, sr_ = np.full(len(U), np.nan), np.full(len(U), np.nan); sf_[ok_], sr_[ok_] = I[ix_g, iy_g] / tot[iy_g], I[iy_g, ix_g] / tot[ix_g]
    U["grn_s_fw"], U["grn_s_rv"] = sf_, sr_; U["d_grn"] = sf_ - sr_
    sq = np.sqrt(M - 1)
    for hq in HQS:
        hx_, hy_ = (U.q_h0_x <= hq).values, (U.q_h0_y <= hq).values; U[f"heritable_x_hq{hq}"], U[f"heritable_y_hq{hq}"] = hx_, hy_
        with np.errstate(divide="ignore", invalid="ignore"):
            kf, kr = np.where(hy_, U.C_0h / U.h0_y, 0.), np.where(hx_, U.C_0h / U.h0_x, 0.)
        U[f"L_fw_hq{hq}"], U[f"L_rv_hq{hq}"] = U.rho_dag_fw - kf * U.self_y, U.rho_dag_rv - kr * U.self_x
        U[f"z_L_fw_hq{hq}"], U[f"z_L_rv_hq{hq}"] = np.sign(U.s15_rho) * U[f"L_fw_hq{hq}"] * sq, np.sign(U.s15_rho) * U[f"L_rv_hq{hq}"] * sq
    ALL = ALL.merge(U, on=["x", "y"], how="left", validate="many_to_one"); ALL.to_csv(f"{OUT}/all_pairs.csv.gz", index=False, compression="gzip")
    P("[save-all] wrote all_pairs.csv.gz:", ALL.shape, "| candidate rows passing Stage I", int((ALL.pass_stage1_15h & (ALL.set == "candidate")).sum()))

    # checks: TF rows pass Stage I with the run's z_rho; C_0h and z_L of the TF set = L_calls (the pipeline's code) under the new package at each HQ
    TFr_ = ALL[ALL.set == "TF with its target"].reset_index(drop=True)
    assert TFr_.pass_stage1_15h.all() and np.allclose(TFr_.s15_z_rho.values, TFset.z_rho_15h.values, atol=1e-6) and np.allclose(TFr_.s15_rho.values, TFset.rho_15h.values, atol=1e-9)

    def calls(zf, zr):
        n = len(zf); q = bh_(np.nan_to_num(2 * norm.sf(np.abs(np.r_[zf, zr])), nan=1)); pf, pr = (q[:n] <= .05) & (zf > 0), (q[n:] <= .05) & (zr > 0)
        return int((pf & ~pr).sum()), int((pr & ~pf).sum())

    for hq in HQS:
        globals()["her"] = HSET[hq]
        try: Qn = L_calls(TFset[["x", "y", "rho_15h"]].copy())
        finally: globals()["her"] = her414
        for c_ in ("C_0h", "z_L_fw", "z_L_rv"):
            mine = TFr_[c_ if c_ == "C_0h" else f"{c_}_hq{hq}"].values; assert np.allclose(mine, Qn[c_].values, atol=1e-9, equal_nan=True), (hq, c_)
    P("check: TF set C_0h and z_L (all pairs, each HQ) equal L_calls under the new package")

    # views used by the null (same names as before)
    TFset = TFr_.assign(d=TFr_.d_grn)                                                  # GRNBoost2 TF set: every TF pair, no h filter
    GP = pd.concat([ALL[ALL[f"cand_hq{hq}"] & ALL.pass_stage1_15h].assign(hq=hq, d=lambda D: D.d_grn) for hq in HQS], ignore_index=True)
    TWP, TWTF = {}, {}
    for hq in HQS:
        hf = lambda D: D[D[f"heritable_x_hq{hq}"] & D[f"heritable_y_hq{hq}"]].assign(z_L_fw=lambda E: E[f"z_L_fw_hq{hq}"], z_L_rv=lambda E: E[f"z_L_rv_hq{hq}"]).reset_index(drop=True)
        TWTF[hq] = hf(TFr_); TWP[hq] = hf(ALL[ALL[f"cand_hq{hq}"] & ALL.pass_stage1_15h]).assign(hq=hq)
        P(f"TwINFER HQ {hq}: TF set pairs {len(TWTF[hq])} TFs {TWTF[hq].x.nunique()} calls (first, target) {calls(TWTF[hq].z_L_fw.values, TWTF[hq].z_L_rv.values)}; candidate pairs {len(TWP[hq])}")
    P("[newpkg] TwINFER TF set (old package: HQ 0.05 720 pairs 33 / 7, HQ 0.10 1,243 pairs 31 / 11):", {hq: (len(v), v.x.nunique(), calls(v.z_L_fw.values, v.z_L_rv.values)) for hq, v in TWTF.items()})

    # 5. draws
    def stat_tw(D): f_, t_ = calls(D.z_L_fw.values, D.z_L_rv.values); return dict(pairs=len(D), pct_first=100 * (D.z_L_fw > D.z_L_rv).mean(), calls_first=f_, calls_target=t_)
    def stat_grn(D): d = D.d.values; d = d[np.isfinite(d) & (d != 0)]; return dict(pairs=len(D), linked=len(d), pct_first=100 * (d > 0).mean() if len(d) else np.nan)

    rows = []
    for hq in HQS:
        rows.append(dict(method="TwINFER", hq=hq, draw=-1, **stat_tw(TWTF[hq]))); rows.append(dict(method="GRNBoost2", hq=hq, draw=-1, **stat_grn(TFset)))
    for hq in HQS:
        cd = CAND[CAND.hq == hq]; byTF = {t: g.cand.values for t, g in cd.groupby("TF")}
        tw_idx = TWP[hq].groupby(["replaces_TF", "x"]).indices; gr_idx = GP[GP.hq == hq].reset_index(drop=True); g_idx = gr_idx.groupby(["replaces_TF", "x"]).indices
        for d_ in range(NDRAW):
            used, pick = set(), {}
            for t in TFS:
                c = [g for g in rng.permutation(byTF[t]) if g not in used]; g = c[0] if c else rng.choice(byTF[t]); used.add(g); pick[t] = g
            itw = np.concatenate([tw_idx.get((t, g), np.array([], int)) for t, g in pick.items()]).astype(int)
            igr = np.concatenate([g_idx.get((t, g), np.array([], int)) for t, g in pick.items()]).astype(int)
            rows.append(dict(method="TwINFER", hq=hq, draw=d_, **stat_tw(TWP[hq].iloc[itw]))); rows.append(dict(method="GRNBoost2", hq=hq, draw=d_, **stat_grn(gr_idx.iloc[igr])))
        P(f"draws HQ {hq} done")
    DR = pd.DataFrame(rows); DR.to_csv(f"{OUT}/draws.csv", index=False)
    srows = []
    for (m_, hq), g in DR.groupby(["method", "hq"], sort=False):
        tf_, nl = g[g.draw == -1].iloc[0], g[g.draw >= 0]
        for s in ("pct_first", "calls_first", "calls_target"):
            if s not in g or g[s].isna().all(): continue
            v = nl[s].values.astype(float); med = np.median(v)
            srows.append(dict(method=m_, hq=hq, stat=s, TF=tf_[s], null_median=med, null_lo=np.percentile(v, 2.5), null_hi=np.percentile(v, 97.5),
                              enrichment=tf_[s] / med if med else np.nan, p_emp_upper=(1 + (v >= tf_[s]).sum()) / (1 + len(v)), p_emp_lower=(1 + (v <= tf_[s]).sum()) / (1 + len(v)), draws=len(v)))
    SU = pd.DataFrame(srows); SU.to_csv(f"{OUT}/summary.csv", index=False)

    # per TF: TF share vs each of its K candidates
    prow = []
    for hq in HQS:
        for m_, TFp, CP in (("TwINFER", TWTF[hq], TWP[hq]), ("GRNBoost2", TFset, GP[GP.hq == hq])):
            for t, gt in TFp.groupby("x"):
                if m_ == "TwINFER": tf_s, tf_n = 100 * (gt.z_L_fw > gt.z_L_rv).mean(), len(gt)
                else: dd = gt.d[np.isfinite(gt.d) & (gt.d != 0)]; tf_s, tf_n = (100 * (dd > 0).mean() if len(dd) else np.nan), len(dd)
                cs = []
                for g, gc in CP[CP.replaces_TF == t].groupby("x"):
                    if m_ == "TwINFER": cs.append((100 * (gc.z_L_fw > gc.z_L_rv).mean(), len(gc)))
                    else: dd = gc.d[np.isfinite(gc.d) & (gc.d != 0)]; cs.append(((100 * (dd > 0).mean() if len(dd) else np.nan), len(dd)))
                cv = np.array([c[0] for c in cs if c[1] >= 10], float)
                prow.append(dict(method=m_, hq=hq, TF=t, TF_heritable=t in HSET[hq], TF_pairs=tf_n, TF_share=tf_s, cand_with_10_pairs=len(cv), cand_median=np.median(cv) if len(cv) else np.nan,
                                 D=tf_s - np.median(cv) if len(cv) else np.nan, percentile=100 * (cv < tf_s).mean() if len(cv) else np.nan))
    PT = pd.DataFrame(prow); PT.to_csv(f"{OUT}/per_tf.csv", index=False)
    json.dump(dict(NDRAW=NDRAW, K=K, HQS=HQS, zstar=float(zstar), seed=20261123, pool=len(pool), TFs=len(TFS), test=TEST), open(f"{OUT}/settings.json", "w"), indent=1)
    pd.set_option("display.width", 250); print(SU.round(4).to_string(index=False))
    print(PT[(PT.method == "TwINFER") | PT.TF_heritable].round(1).to_string(index=False))
    print(PT[PT.method == "GRNBoost2"].groupby("hq").agg(TFs=("TF", "size"), median_D=("D", "median"), TFs_above_all_cands=("percentile", lambda v: int((v == 100).sum()))).to_string()); P("wrote", OUT)
