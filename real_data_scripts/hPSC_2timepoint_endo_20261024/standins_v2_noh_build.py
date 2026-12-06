#!/usr/bin/env python3
"""Stand-in genes v2 (no h filter, tight h match) for the TF edges of the hPSC endo2 direction comparison. NOT FINAL.
[2026-12-03, user: "how would we define stand-ins for these TF edges?" -> definition proposed in the chat -> "yes"]

Use      : the same stand-in genes for all four methods. A stand-in s of TF t takes t's place and keeps t's targets:
             GRNBoost2 / GENIE3 / SCODE: s -> every ChIP target of t (the 1,762,626-edge TF -> non-TF universe of four_methods_top_calls.py), scored from the
             existing all-gene fits (every gene is a possible regulator there: checked 2026-12-03);
             TwINFER: s -> t's Stage I targets that pass Stage I with s (|z_rho 15 h| >= z*), as the matched null of 2026-11-22.
TFs      : the 525 TFs of the 1,762,626-edge universe (any-cell ChIP list, Lambert TFs -> non-TF targets, both genes in the 8,676-gene fit).
Pool     : as matched_null_twinfer_grnboost2.py = non-TF genes detected >= 5 % at 0 h AND 15 h, not on exclusion list B, minus MT-, MALAT1, XACT, NEAT1, XIST,
           TSIX, RPL23AP7.  Per TF t, removed: t's Stage I targets, genes co-varying with t (|z_rho 15 h (s, t)| >= z*: a gene downstream of t carries t's
           signal), genes with h0 <= 0 when h0_t > 0 (k = C_0h / h needs h > 0; the no-h TwINFER set is h > 0 in both genes).
           NO heritable-status rule (the v1 stand-ins required the same status at q <= 0.1).
           [v2, 2026-12-03, user "yes": was ALL of t's ChIP targets removed -> job 4660721 failed (THAP11 25 genes); ChIP binding is too broad to mean downstream
           (POU5F1 binds 6,512 of the 7,958 pool genes); co-variation with t already removes genes carrying t's signal]
h match  : [v2] HARD gate |log2(h0_s / h0_t)| <= 0.5 (<= 1.41x); K_t = up to K nearest inside the gate, at least KMIN = 5; only if fewer than KMIN genes pass,
           the gate widens to 1 -> 2 (recorded per TF in h_gate). K therefore varies by TF (the most heritable TFs have few genes of their h: only 50 pool genes
           have h0 > 0.3). (v1: gate 0.25 widening until K = 30 genes -> MIXL1 / GATA6 / SOX17 / HAND1 at 2-4x h.)
           TFs with h0_t <= 0: gate = pool genes with h0 <= 0 (recorded as h_gate = -1); those TFs have no TwINFER pairs.
Distance : Euclidean on pool-standardised log mean CP10k 0 h / 15 h, detection 0 h / 15 h, change (log mean 15 h - 0 h), h0, h15, log1p(# of t's Stage I targets
           passing Stage I with the gene); the K_t nearest inside the gate.
h        : package clone_twin_stats_matrix, variance="package", twins only (include_singletons=False) = the matched null's h0 (checked against h_new_vs_old.csv);
           h15 the same at 15 h. Stage I: rho / z_rho at 15 h with singletons (as the TF set), z* = the any-cell TF set's cut (3.0522).
Output   : analysis_data/hpsc_cross_correlation/standins_v2_noh_20261203{_test}/
             candidates.csv      (TF, rank, cand, dist, h_gate, log2_h_ratio, cand_pass, TF_pass, cand_/TF_ features)
             standin_pairs_stage1.csv.gz (TF, x = stand-in, y = t's Stage I target, rho_15h, z_rho_15h, pass_stage1_15h) for every candidate
             gene_features.csv   (every universe gene: features, h0, h15, TF flag, pool flag)
             summary_per_tf.csv  (per TF: n ChIP targets, n Stage I targets, gate, K_t, median |log2 h ratio|, median h of candidates / TF), settings.json
             stage1_matrix.npz   [v2] pool x columns Stage I rho / z_rho (float32), pool, cols: re-matching without recomputing (REUSE=1)
env      : TEST=1 (20 TFs = 10 largest Stage I sets + 10 others, pool 1,500 genes, K 10) -> folder _test; K (30); REUSE=1 (load stage1_matrix.npz)
Runtime  : ~30-45 min (Stage I matrix 7,958 pool genes x ~5,400 columns), ~5 GB.
"""
import functools, inspect, json, os, sys, time
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    TEST_V2 = os.environ.get("TEST") == "1"; K = 10 if TEST_V2 else int(os.environ.get("K", "30")); KMIN, GATES = 5, (0.5, 1.0, 2.0)   # [v2] hard h gate 0.5, K_t >= KMIN   # [2026-12-03 FIX: was TEST, overwritten to False by sections 1-3 (job 4660720 ran the full pool / 525 TFs with K 10)]
    # VARIANT = os.environ.get("VARIANT", ""); assert VARIANT in ("", "nocovary", "nohgate"), VARIANT   # [2026-12-03 variants] nocovary: co-varying genes allowed; nohgate: no h ratio window
    # if VARIANT == "nohgate": GATES = (np.inf,)   # h only in the distance (h0 > 0 still required when the TF's h0 > 0); K_t = K
    # [2026-12-03 evening, user: "I want to match neither covariance/h-gate"] + nocovary_nohgate = both rules off
    # VARIANT = os.environ.get("VARIANT", ""); assert VARIANT in ("", "nocovary", "nohgate", "nocovary_nohgate"), VARIANT   # nocovary: co-varying genes allowed; nohgate: no h ratio window
    # NOCOVARY, NOHGATE = VARIANT in ("nocovary", "nocovary_nohgate"), VARIANT in ("nohgate", "nocovary_nohgate")
    # [2026-12-03 night, user: "it is best to not use h in any argument beyond technical detail of TwINFER" -> "yes"] + nocovary_nohgate_nohdist: both rules off AND
    # h0 / h15 removed from the matching distance; h0 > 0 of the candidate (when the TF's h0 > 0) is kept: TwINFER can only test pairs with h > 0 (k = C_0h / h)
    VARIANT = os.environ.get("VARIANT", ""); assert VARIANT in ("", "nocovary", "nohgate", "nocovary_nohgate", "nocovary_nohgate_nohdist"), VARIANT
    NOCOVARY, NOHGATE = VARIANT in ("nocovary", "nocovary_nohgate", "nocovary_nohgate_nohdist"), VARIANT in ("nohgate", "nocovary_nohgate", "nocovary_nohgate_nohdist")
    NOHDIST = VARIANT == "nocovary_nohgate_nohdist"
    if NOHGATE: GATES = (np.inf,)   # h only in the distance (h0 > 0 still required when the TF's h0 > 0); K_t = K
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX", "K"): os.environ.pop(k_, None)   # sections 1-3 run in full mode (their checks need the full TF set)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_ORIG).parameters:   # sections 1-3 validated with the OLD behaviour pinned (as matched_null_twinfer_grnboost2.py)
        _czs.clone_twin_stats_matrix = functools.partial(_ORIG, variance="package", include_singletons=True); print("pinned (sections 1-3 validation): variance=package, include_singletons=True", flush=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics"); assert "# 3. TF set and checks" in src[:cut]
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, use, det, tgts, STANDIN_EXCL, LAMBERT, P, N ...
    TEST = TEST_V2
    CTS_TW = functools.partial(_ORIG, variance="package", include_singletons=False); CTS_S1 = functools.partial(_ORIG, variance="package", include_singletons=True)
    # OUT = f"{N}/standins_v2_noh_20261203{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(20261203)
    OUT = f"{N}/standins_v2_noh_20261203{'_' + VARIANT if VARIANT else ''}{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(20261203)
    MN = f"{N}/matched_null_20261122_newpkg_anycell"

    # 1. any-cell TF set (Stage I at 15 h, no h filter; the matched null's TF set), z*, Stage I targets per TF
    _T = pd.read_csv(f"{N}/anycell_allstandins_repairing_noh/tested_pairs.csv.gz", usecols=["set", "x", "y", "rho_15h", "z_rho_15h"], low_memory=False)
    TFS1 = _T[_T.set == "TF with its target"].reset_index(drop=True); del _T; zstar = TFS1.z_rho_15h.abs().min(); own = TFS1.groupby("x").y.apply(set).to_dict()
    assert abs(zstar - 3.0522194844) < 1e-6, zstar; assert json.load(open(f"{MN}/settings.json"))["zstar"] == float(zstar)
    P(f"any-cell TF set {len(TFS1)} pairs, {TFS1.x.nunique()} TFs, z* = {zstar:.4f}")

    # 2. the 1,762,626-edge ChIP universe (as four_methods_top_calls.py)
    FIT = np.load(f"{N}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True)["genes"]; fitg = set(FIT); assert fitg <= set(use) and len(fitg) == 8676, "fit genes not in the universe"   # fit = universe (9,990) minus exclusion list B (+ POU5F1)
    E = pd.read_csv("/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv", sep="\t", header=None, names=["x", "y"])   # read only
    E = E[E.x.isin(fitg) & E.y.isin(fitg) & (E.x != E.y) & ~E.y.str.upper().isin(LAMBERT)].drop_duplicates().reset_index(drop=True); assert len(E) == 1762626, len(E)
    chip = E.groupby("x").y.apply(set).to_dict(); TFS = sorted(chip, key=lambda t: (-len(own.get(t, ())), -len(chip[t]), t)); assert len(TFS) == 525
    assert all(own[t] <= chip[t] for t in own if t in chip), "Stage I targets not in the ChIP universe"
    P(f"ChIP universe {len(E)} edges, {len(TFS)} TFs ({sum(t in own for t in TFS)} with Stage I targets)")

    # 3. h at 0 h and 15 h (twins only, new package); h0 must equal the matched null's
    hv = {t: np.zeros(len(use)) for t in ("T0", "T15")}
    for t in hv:
        for a in range(0, len(use), 1000): hv[t][a:a + 1000] = CTS_TW(X[t][:, a:a + 1000].astype(float), X[t][:, :1].astype(float), CL[t], keys=["h_x"])["h_x"].ravel()
    H0, H15 = pd.Series(hv["T0"], index=use), pd.Series(hv["T15"], index=use)
    Hn = pd.read_csv(f"{MN}/h_new_vs_old.csv", index_col="gene"); assert np.allclose(H0[Hn.index].values, Hn.h0_new.values, atol=1e-12, rtol=0), "h0 differs from the matched null"
    P("check: h0 (twins only) equals the matched null's h_new_vs_old.csv")

    # 4. pool
    pool = np.array([g for g in tgts if not STANDIN_EXCL(g)]); assert len(pool) == json.load(open(f"{MN}/settings.json"))["pool"], len(pool)
    if TEST:
        TFS = [t for t in TFS if t in own][:10] + list(rng.choice([t for t in TFS if t not in own] or TFS[10:], 10, replace=False))
        pool = np.sort(rng.choice(pool, 1500, replace=False))
    P(f"pool {len(pool)} genes, {len(TFS)} TFs, K {K}")

    # 5. Stage I (15 h, with singletons) of every pool gene against (a) the Stage I targets of the TFs, (b) the TFs themselves
    ty = np.array(sorted(set().union(*[own.get(t, set()) for t in TFS]))); cols = np.r_[ty, np.array(sorted(set(TFS) - set(ty)))]; ci_ = uix[cols].values
    ZR = np.empty((len(pool), len(cols)), np.float32); RH = np.empty_like(ZR); t0 = time.time()
    # REUSE = os.environ.get("REUSE") == "1" and os.path.exists(f"{OUT}/stage1_matrix.npz")
    MAT = os.environ.get("MATRIX", f"{OUT}/stage1_matrix.npz"); REUSE = os.environ.get("REUSE") == "1" and os.path.exists(MAT)   # [variants] MATRIX = the v2 folder's matrix
    if REUSE:   # [v2] saved matrix of an earlier run of this script (same pool / columns asserted)
        _M = np.load(MAT, allow_pickle=True); assert list(_M["pool"]) == list(pool) and list(_M["cols"]) == list(cols); ZR, RH = _M["z_rho"], _M["rho"]; del _M; P("Stage I matrix loaded")
    for a in (range(0, len(pool), 25) if not REUSE else []):
        S = CTS_S1(X["T15"][:, uix[pool[a:a + 25]].values].astype(float), X["T15"][:, ci_].astype(float), CL["T15"], chunk_y=1000, keys=["rho", "z_rho"])
        RH[a:a + 25], ZR[a:a + 25] = S["rho"], S["z_rho"]
        if a % 1000 == 0: P(f"  Stage I matrix {a}/{len(pool)} ({time.time() - t0:.0f} s)")
    cpos = pd.Series(np.arange(len(cols)), index=cols)
    for i, g in enumerate(pool):
        if g in cpos.index: ZR[i, cpos[g]] = 0; RH[i, cpos[g]] = 0   # no self pair
    if not REUSE: np.savez(f"{OUT}/stage1_matrix.npz", z_rho=ZR, rho=RH, pool=pool, cols=cols)   # [v2] saved (self pairs already 0)
    PASS = np.abs(ZR) >= zstar - 1e-9
    # check: Stage I of a few TF-set pairs whose target is in the pool and regulator column... (TF -> target pairs are not pool rows; check pool x target against a direct call)
    _i = rng.choice(len(pool), 3, replace=False); _j = rng.choice(len(ty), 50, replace=False) if len(ty) >= 50 else np.arange(len(ty))
    _S = CTS_S1(X["T15"][:, uix[pool[_i]].values].astype(float), X["T15"][:, uix[ty[_j]].values].astype(float), CL["T15"], keys=["z_rho"])["z_rho"]
    _S[pool[_i][:, None] == ty[_j][None, :]] = 0; assert np.allclose(_S, ZR[np.ix_(_i, _j)], atol=1e-4), "Stage I matrix check"
    P(f"Stage I done: {len(pool)} x {len(cols)} ({time.time() - t0:.0f} s); check vs direct call ok")

    # 6. features (pool-standardised)
    lm = {t: np.log1p(X[t].mean(0)) for t in ("T0", "T15")}
    F = pd.DataFrame({"lmean0": lm["T0"], "lmean15": lm["T15"], "det0": det["T0"][use].values, "det15": det["T15"][use].values, "change": lm["T15"] - lm["T0"],
                      "h0": H0.values, "h15": H15.values}, index=use)
    F.assign(is_TF=pd.Index(use).str.upper().isin(LAMBERT), in_pool=pd.Index(use).isin(pool)).rename_axis("gene").to_csv(f"{OUT}/gene_features.csv")
    # Fp = F.loc[pool]; mu, sd = Fp.mean(), Fp.std().replace(0, 1); Fz = ((Fp - mu) / sd).values; h0p = Fp.h0.values   # [2026-12-03 night replaced: DCOLS]
    DCOLS = [c for c in F.columns if not (NOHDIST and c in ("h0", "h15"))]   # distance features (nohdist: no h)
    Fp = F.loc[pool]; mu, sd = Fp[DCOLS].mean(), Fp[DCOLS].std().replace(0, 1); Fz = ((Fp[DCOLS] - mu) / sd).values; h0p = Fp.h0.values; P("distance features:", DCOLS)
    with np.errstate(divide="ignore", invalid="ignore"): lnp_sd = np.log1p(PASS[:, :len(ty)].sum(1)).std()

    # 7. candidates per TF
    crow, srow, prow = [], [], []
    for t in TFS:
        yt = np.array(sorted(own.get(t, set()))); jt = cpos[yt].values if len(yt) else np.array([], int)
        npass = PASS[:, jt].sum(1) if len(jt) else np.zeros(len(pool), int); tf_pass = len(jt)
        co = PASS[:, cpos[t]] if t in cpos.index else np.zeros(len(pool), bool)   # co-varies with t itself
        # ok = ~np.isin(pool, list(chip[t])) & (pool != t) & ~co   # v1: all ChIP targets removed
        # ok = ~np.isin(pool, yt) & (pool != t) & (~co if VARIANT != "nocovary" else True)   # [variants] nocovary keeps co-varying genes
        ok = ~np.isin(pool, yt) & (pool != t) & (~co if not NOCOVARY else True)   # [variants] nocovary / nocovary_nohgate keep co-varying genes
        # ok = ~np.isin(pool, yt) & (pool != t) & ~co                 # [v2] Stage I targets of t removed (+ co-varying with t)
        ht = F.loc[t, "h0"]; assert np.isfinite(ht), (t, "h0 not finite")
        if ht > 0:
            ok &= h0p > 0
            with np.errstate(divide="ignore", invalid="ignore"): lr = np.abs(np.log2(h0p / ht))
            # for gate in (0.25, 0.5, 1.0, 2.0):   # v1
            #     if (ok & (lr <= gate)).sum() >= K: break
            for gate in GATES:                     # [v2] hard gate 0.5; wider only when < KMIN genes
                if (ok & (lr <= gate)).sum() >= KMIN: break
            okg = ok & (lr <= gate)
        else:
            gate = -1.0; lr = np.full(len(pool), np.nan); okg = ok & (h0p <= 0)
        # assert okg.sum() >= K, (t, "fewer than K candidates", okg.sum())   # v1
        assert okg.sum() >= KMIN, (t, "fewer than KMIN candidates", okg.sum()); Kt = int(min(K, okg.sum()))
        # ft = ((F.loc[t] - mu) / sd).values   # [2026-12-03 night replaced: DCOLS]
        ft = ((F.loc[t, DCOLS] - mu) / sd).values
        Dm = ((Fz - ft) ** 2).sum(1) + ((np.log1p(npass) - np.log1p(tf_pass)) / max(lnp_sd, 1e-9)) ** 2
        Dm = np.where(okg, Dm, np.inf); ci = np.argsort(Dm, kind="stable")[:Kt]
        for r_, i in enumerate(ci):
            crow.append(dict(TF=t, rank=r_, cand=pool[i], dist=float(Dm[i]), h_gate=gate, log2_h_ratio=float(np.log2(h0p[i] / ht)) if ht > 0 else np.nan,
                             cand_pass=int(npass[i]), TF_pass=tf_pass, n_chip_targets=len(chip[t]),
                             **{f"cand_{c}": float(Fp.iloc[i][c]) for c in F.columns}, **{f"TF_{c}": float(F.loc[t][c]) for c in F.columns}))
            if len(jt): prow.append(pd.DataFrame(dict(TF=t, x=pool[i], y=yt, rho_15h=RH[i, jt], z_rho_15h=ZR[i, jt], pass_stage1_15h=PASS[i, jt])))
        hc = Fp.h0.values[ci]
        srow.append(dict(TF=t, n_chip_targets=len(chip[t]), n_stage1_targets=tf_pass, h0_TF=ht, h_gate=gate, n_in_gate=int(okg.sum()), K_t=Kt, n_excluded_covary=int((co & ~np.isin(pool, list(chip[t]))).sum()),
                         median_abs_log2_h_ratio=float(np.nanmedian(np.abs(lr[ci]))) if ht > 0 else np.nan, median_h0_cand=float(np.median(hc)), median_cand_pass=float(np.median(npass[ci]))))
    CAND = pd.DataFrame(crow); CAND.to_csv(f"{OUT}/candidates.csv", index=False)
    SP = pd.concat(prow, ignore_index=True) if prow else pd.DataFrame(); SP.to_csv(f"{OUT}/standin_pairs_stage1.csv.gz", index=False)
    SU = pd.DataFrame(srow); SU.to_csv(f"{OUT}/summary_per_tf.csv", index=False)
    _k = CAND.groupby("TF").cand.nunique(); assert _k.between(KMIN, K).all() and (_k == SU.set_index("TF").K_t[_k.index]).all(); assert not CAND.cand.str.upper().isin(LAMBERT).any()
    assert all(c not in own.get(t, set()) for t, c in zip(CAND.TF, CAND.cand)), "a candidate is a Stage I target of its TF"   # [v2] was: not a ChIP target
    assert (CAND.h_gate.isin([-1.0]) | (CAND.log2_h_ratio.abs() <= CAND.h_gate + 1e-12)).all(), "candidate outside its h gate"
    P(f"candidates {len(CAND)} ({CAND.cand.nunique()} genes), stand-in Stage I pairs {len(SP)} ({int(SP.pass_stage1_15h.sum()) if len(SP) else 0} pass)")
    P("h gate per TF:", SU.h_gate.value_counts().to_dict(), "| K_t:", SU.K_t.describe()[["min", "50%", "max"]].to_dict(), "| TFs with K_t < K:", int((SU.K_t < K).sum()),
      "| median |log2 h ratio| over TFs:", round(float(SU.median_abs_log2_h_ratio.median()), 3))
    P(SU.sort_values("h0_TF", ascending=False).head(12)[["TF", "h0_TF", "h_gate", "n_in_gate", "K_t", "median_abs_log2_h_ratio"]].to_string(index=False))
    json.dump(dict(K=K, KMIN=KMIN, zstar=float(zstar), seed=20261203, pool=len(pool), TFs=len(TFS), gates=list(GATES), exclusion="Stage I targets" + ("" if NOCOVARY else " + co-varying with TF"), variant=VARIANT or "v2", distance_features=DCOLS, matrix=MAT,
                   test=TEST, chip_edges=len(E)), open(f"{OUT}/settings.json", "w"), indent=1)
    P("done", OUT)
