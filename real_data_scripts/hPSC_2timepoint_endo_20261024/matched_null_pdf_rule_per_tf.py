#!/usr/bin/env python3
"""Per-TF matched stand-in test with yscher's PDF direction rule (re-pairing test). NOT FINAL.
[2026-11-23 night, user: "use the PDF rule for the per-TF stand-in test"]
PDF   : yscher, 'Direction of TF-target pairs from cross-sample twins: data, filters and test' (2026-11-19) = rule (d) of direction_pipeline_endo2.py,
        copied here line by line: z, z' = standardised clone means of ranks at 0 h / 15 h over the M = 315 cross clones; rho_dag = mean z z';
        L = mean e z', e = z(x) - k z(y), k = C_0h / h_y (0 h); p(rho_dag) = two-sided re-pairing p (DRAWS re-pairings, (1 + count) / (DRAWS + 1));
        p(L) = max(re-pairing p with k fixed, normal p with sigma_L^2 = V_e V' / (M - 1) + rho_dag(y -> y)^2 sigma_k^2), sigma_k = delete-one-clone
        jackknife over the 0 h clones with sisters; p(direction) = max(p(rho_dag), p(L)), = 1 when rho_dag and L have opposite signs.
Pairs : the matched-null pairs (matched_null_20261122_newpkg/all_pairs.csv.gz, new package): TF set = TF pairs with x, y heritable at 0 h (HQ);
        stand-in pairs = cand_hq & Stage I & x, y heritable. Genes = our universe (detected >= 5 % of clone-labelled cells at 0 h AND 15 h), not yscher's
        pair set. k from the matched null (C_0h = tw0_rho_s and h0_y, twins only); sigma_k recomputed with the same package setting (twins only).
BH    : as the PDF: ONE BH per HQ over both directions of every tested pair (TF set + all stand-in pairs), q <= 0.05 [user 2026-11-23 night: "we changed
        that to do BH on everything"; replaces the 11-19 per-set BH]. A direction is called when it passes; 'first' = x -> y passes, 'target' = y -> x
        passes (a pair can count in both). Calls are fixed per pair; a draw counts the calls of its stand-ins.
Null  : NDRAW draws of one candidate per TF (seed 20261123, procedure of the matched null / clone-axes run); BH redone per draw.
Readouts per HQ:
  set level : TF first / target calls vs null (median, 97.5 %, p).
  per TF    : TF's first and target calls; null = calls of the stand-in that replaced it in each draw; p_TF = (1 + #draws stand-in first >= TF first) /
              (1 + NDRAW); D = TF first rate - null mean rate (calls per pair); net = first - target.
  widespread: sign test and Wilcoxon of D over TFs; # TFs with p_TF <= 0.05 vs binomial(n_TF, 0.05); leave-one-TF-out set-level p.
Checks: rho_dag, self, L in z form equal all_pairs; recomputed C_0h / h_y (twins only, all cells) equal the matched null; scramble check (null SD / exact SD ~ 1).
Output: analysis_data/hpsc_cross_correlation/matched_null_20261122_newpkg/pdf_rule_per_tf{_test}/{pairs.csv.gz, set_level.csv, per_tf.csv, widespread.csv,
        leave_one_out.csv, settings.json}
env   : DRAWS (20000), RDRAWS (200000 refinement draws), REFINE_MAX (10), NDRAW (1000), TEST=1 (DRAWS 500, RDRAWS 2000, NDRAW 30, sigma_k from 20 sister clones: checks only)
"""
import functools, inspect, json, os, sys
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    TEST_ = os.environ.get("TEST") == "1"; DRAWS = 500 if TEST_ else int(os.environ.get("DRAWS", "20000")); NDRAW = 30 if TEST_ else int(os.environ.get("NDRAW", "1000"))
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX", "NDRAW"): os.environ.pop(k_, None)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_ORIG).parameters:
        _czs.clone_twin_stats_matrix = functools.partial(_ORIG, variance="package", include_singletons=True); print("pinned (sections 1-3 validation): variance=package, include_singletons=True", flush=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics"); assert "# 3. TF set and checks" in src[:cut]
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, Z0, Z1 (M x genes), M, P, N ...
    from scipy.stats import norm, binomtest, wilcoxon
    CTS_TW = functools.partial(_ORIG, variance="package", include_singletons=False)   # matched null: C_0h and h twins only (rho_s / h do not depend on variance)
    # FOLD = f"{N}/matched_null_20261122_newpkg"; OUT = f"{FOLD}/pdf_rule_per_tf{'_test' if TEST_ else ''}"   # [2026-11-23 night replaced: env FOLDER, TFONLY]
    TFONLY = os.environ.get("TFONLY") == "1"
    QMAX = float(os.environ["QMAX"]) if os.environ.get("QMAX") else None   # [2026-11-26, user: "real PDF-rule calls at 0.2, 0.3"] TFONLY pairs by the 0 h heritability q-value instead of the hq 0.1 flag: TF pairs with q_h0_x, q_h0_y <= QMAX (use with TFONLY=1, OUTTAG, FAST=1)
    EXTRA05 = os.environ.get("EXTRA05") == "1"   # [2026-11-23 night, user: "run just the stand-in pairs and add error correction on top"] only the hq 0.05 stand-in
    # rows that the old cand_hq0.1 prefilter dropped (cand_hq0.05 & ~cand_hq0.1, Stage I, heritable at 0.05); writes pairs.csv.gz and exits (BH / draws: combine script)   # [2026-11-23 night, user: "so do any cell?"] TF pairs only (no stand-ins, BH over the TF set; no draws)
    FOLD = f"{N}/{os.environ.get('FOLDER', 'matched_null_20261122_newpkg')}"; OUT = f"{FOLD}/pdf_rule_per_tf{'_tfonly' if TFONLY else ''}{'_extra05' if EXTRA05 else ''}{os.environ.get('OUTTAG', '')}{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True); HQS = (0.10, 0.05); FDR = 0.05   # [2026-11-24] env OUTTAG: output folder suffix (so reruns do not overwrite earlier results)

    def bh(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q

    HTARGET = os.environ.get("HTARGET") == "1"; assert not (HTARGET and os.environ.get("HPOS") == "1"), "HTARGET replaces HPOS"   # [2026-12-03] see the pair filter
    cols = ["set", "x", "y", "replaces_TF", "pass_stage1_15h", "rho_dag_fw", "rho_dag_rv", "self_x", "self_y", "C_0h", "h0_x", "h0_y", "q_h0_x", "q_h0_y"] + \
           [f"{c}{hq}" for hq in HQS for c in ("cand_hq", "heritable_x_hq", "heritable_y_hq", "L_fw_hq", "L_rv_hq")]
    parts = []
    for ch in pd.read_csv(f"{FOLD}/all_pairs.csv.gz", usecols=cols, low_memory=False, chunksize=2_000_000):
        tf_ = (ch.set == "TF with its target").values; hx, hy = ch["heritable_x_hq0.1"].values, ch["heritable_y_hq0.1"].values
        # keep = (tf_ & hx & hy) | (ch["cand_hq0.1"].values & ch.pass_stage1_15h.values & ~tf_ & hx & hy); parts.append(ch[keep])   # [2026-11-23 night FIX: hq 0.05 candidates are
        # not a subset of hq 0.1 candidates (2,137 of 15,905 hq 0.05 stand-in pairs were dropped); heritable at 0.05 IS a subset of 0.1]
        # cq = (ch["cand_hq0.1"].values | ch["cand_hq0.05"].values) & ~TFONLY   # [BUG: ~ on a Python bool gives -2/-1 -> integer mask (job 3670955 failed)]
        cq = (ch["cand_hq0.1"].values | ch["cand_hq0.05"].values) & (not TFONLY)
        keep = (tf_ & hx & hy) | (cq & ch.pass_stage1_15h.values & ~tf_ & hx & hy)
        if QMAX is not None: keep = tf_ & (ch.q_h0_x.values <= QMAX) & (ch.q_h0_y.values <= QMAX)
        if os.environ.get("HPOS") == "1": keep = keep & (ch.h0_x.values > 0) & (ch.h0_y.values > 0)   # [2026-11-26, user: "add 0.5"] only pairs with h > 0 in both genes: k = C_0h / h is undefined at h = 0 (those pairs cannot be called)
        # [2026-12-03, user (top-15 TF network): "what if you checked one direction - when h of target is not 0"] HTARGET=1 (instead of HPOS=1): x -> y needs only
        # the target's h (k_fw = C_0h / h_y), so a pair is kept when at least one gene has h > 0; the direction INTO an h = 0 gene gets NaN (untestable) below.
        if HTARGET: keep = keep & ((ch.h0_x.values > 0) | (ch.h0_y.values > 0))
        if EXTRA05: keep = ~tf_ & ch["cand_hq0.05"].values & ~ch["cand_hq0.1"].values & ch.pass_stage1_15h.values & ch["heritable_x_hq0.05"].values & ch["heritable_y_hq0.05"].values
        # [2026-12-02, user: "do a stand-in for twinfer with no h-filter"] NOHFILT=1: TF pairs AND their stand-in pairs (cand_hq0.1 | cand_hq0.05), Stage I, h > 0 in both genes,
        # no heritability flag (TF part = the 43,733 pairs of the q05hpos run). Use with NODRAWS=1, FAST=1, OUTTAG; NCHUNK / CHUNK split by TF (see below).
        if os.environ.get("NOHFILT") == "1":
            cq_ = (ch["cand_hq0.1"].values | ch["cand_hq0.05"].values).astype(bool)
            keep = ch.pass_stage1_15h.values.astype(bool) & (tf_ | (cq_ & ~tf_)) & (ch.h0_x.values > 0) & (ch.h0_y.values > 0)
        parts.append(ch[keep])
    # T = pd.concat(parts, ignore_index=True); del parts; CAND = pd.read_csv(f"{FOLD}/candidates.csv")   # [2026-11-26 replaced: NODRAWS folders have no candidates.csv]
    NODRAWS = os.environ.get("NODRAWS") == "1"   # [2026-11-26, user: TF -> TF run] write pairs.csv.gz and stop (no stand-in draws: the folder has no candidates.csv)
    T = pd.concat(parts, ignore_index=True); del parts; CAND = None if NODRAWS else pd.read_csv(f"{FOLD}/candidates.csv")
    # [2026-12-03, user: stand-ins v2 for the TF edges -> "twinfer?"] INPAIRS = csv of extra stand-in pairs (standins_v2_noh_build.py: standin_pairs_stage1.csv.gz;
    # columns TF, x, y, pass_stage1_15h). Rows passing Stage I with h0 > 0 in both genes are appended as set "stand-in v2" (replaces_TF = TF); h0 / q_h0 from
    # h_new_vs_old.csv (twins-only h of the matched null); rho_dag, self, C_0h are computed below (after the chunk split) and then go through the same checks
    # (C_0h, h0 against kstats). Their heritable_* / cand_* flags are False (the L check is restricted to the matched-null rows). Use with TFONLY=1 QMAX=0.5
    # HPOS=1 (TF part = the 43,733 pairs of the q05hpos run), NODRAWS=1, FAST=1, NCHUNK / CHUNK.
    INPAIRS = os.environ.get("INPAIRS")
    if INPAIRS:
        _S = pd.read_csv(INPAIRS); _S = _S[_S.pass_stage1_15h.astype(bool)]; _H = pd.read_csv(f"{FOLD}/h_new_vs_old.csv", index_col="gene")
        _S = _S[(_H.h0_new.reindex(_S.x).values > 0) & (_H.h0_new.reindex(_S.y).values > 0)].reset_index(drop=True)
        _A = pd.DataFrame({"set": "stand-in v2", "x": _S.x.values, "y": _S.y.values, "replaces_TF": _S.TF.values, "pass_stage1_15h": True,
                           "h0_x": _H.h0_new.reindex(_S.x).values, "h0_y": _H.h0_new.reindex(_S.y).values, "q_h0_x": _H.q_new.reindex(_S.x).values, "q_h0_y": _H.q_new.reindex(_S.y).values})
        for c_ in T.columns:
            if c_ not in _A: _A[c_] = False if (c_.startswith("cand_hq") or c_.startswith("heritable_")) else np.nan
        T = pd.concat([T, _A[T.columns]], ignore_index=True); del _S, _A
        P(f"INPAIRS: + {int((T.set == 'stand-in v2').sum())} stand-in v2 pairs ({INPAIRS})")
    for hq in HQS[1:]:   # HQ 0.05 rows are a subset of the HQ 0.1 rows
        assert not (T[f"heritable_x_hq{hq}"] & ~T["heritable_x_hq0.1"]).any() and not (T[f"heritable_y_hq{hq}"] & ~T["heritable_y_hq0.1"]).any(), "HQ 0.05 heritable not a subset"   # [FIX: cand subset claim removed]
    if TEST_ and not (TFONLY or EXTRA05): T = pd.concat([T[T.set == "TF with its target"], T[T.set != "TF with its target"].sample(3000, random_state=0)], ignore_index=True)
    # [2026-12-02, user: "do a stand-in for twinfer with no h-filter"] NCHUNK / CHUNK (with NOHFILT): keep the pairs of one group of TFs (TF pairs with x = TF, stand-in pairs with
    # replaces_TF = TF). TFs are assigned greedily (largest pair count first, ties by name) to the chunk with the fewest pairs. The re-pairing / refinement RNG
    # calls do not depend on the pairs, so a chunk gives the same p as one run over all pairs (TF pairs must reproduce the q05hpos run).
    PFILE = "pairs.csv.gz"
    if os.environ.get("NCHUNK"):
        NCH, ICH = int(os.environ["NCHUNK"]), int(os.environ["CHUNK"]); own = np.where(T.set == "TF with its target", T.x, T.replaces_TF); assert pd.notna(own).all(), "stand-in without replaces_TF"
        vc_ = pd.Series(own).value_counts(); ld = pd.DataFrame({"tf": vc_.index.astype(str), "n": vc_.values}).sort_values(["n", "tf"], ascending=[False, True])
        bins_, asg = np.zeros(NCH), {}
        for tf__, n__ in zip(ld.tf, ld.n): j_ = int(np.argmin(bins_)); asg[tf__] = j_; bins_[j_] += n__
        T = T[pd.Series(own).map(asg).values == ICH].reset_index(drop=True); PFILE = f"pairs_chunk{ICH:02d}.csv.gz"
        P(f"chunk {ICH}/{NCH}: {sum(v == ICH for v in asg.values())} TFs, {len(T)} pairs (chunk sizes min {bins_.min():.0f} max {bins_.max():.0f})")
    isTF = (T.set == "TF with its target").values; xi, yi = uix[T.x].values, uix[T.y].values; P("pairs", len(T), "TF", int(isTF.sum()))
    if INPAIRS and (T.set == "stand-in v2").any():   # [2026-12-03] fill the stand-in v2 rows (same formulas as the checks below / the matched null)
        _i = np.flatnonzero((T.set == "stand-in v2").values); _x, _y = xi[_i], yi[_i]
        T.loc[_i, "rho_dag_fw"], T.loc[_i, "rho_dag_rv"] = (Z0[:, _x] * Z1[:, _y]).mean(0), (Z0[:, _y] * Z1[:, _x]).mean(0)
        T.loc[_i, "self_x"], T.loc[_i, "self_y"] = (Z0[:, _x] * Z1[:, _x]).mean(0), (Z0[:, _y] * Z1[:, _y]).mean(0)
        _c = np.empty(len(_i)); _sub = T.iloc[_i]
        for _g, _r in _sub.groupby("x").indices.items():   # C_0h = rho_s at 0 h, twins only (as the matched null's tw0_rho_s)
            _c[_r] = CTS_TW(X["T0"][:, [uix[_g]]].astype(float), X["T0"][:, uix[_sub.y.values[_r]].values].astype(float), CL["T0"], keys=["rho_s"])["rho_s"].ravel()
        T.loc[_i, "C_0h"] = _c; P(f"INPAIRS: filled rho_dag / self / C_0h for {len(_i)} stand-in v2 pairs")

    # 1. z form + checks (all pairs here have x and y heritable -> k = C_0h / h0 in both directions, same at both HQ)
    kf, kr = (T.C_0h / T.h0_y).values, (T.C_0h / T.h0_x).values
    f_d, r_d = (Z0[:, xi] * Z1[:, yi]).mean(0), (Z0[:, yi] * Z1[:, xi]).mean(0); sx_d, sy_d = (Z0[:, xi] * Z1[:, xi]).mean(0), (Z0[:, yi] * Z1[:, yi]).mean(0)
    for a_, b_, nm in ((f_d, T.rho_dag_fw, "rho_dag_fw"), (r_d, T.rho_dag_rv, "rho_dag_rv"), (sy_d, T.self_y, "self_y"), (sx_d, T.self_x, "self_x")):
        d_ = np.nanmax(np.abs(a_ - b_.values)); P(f"check {nm}: max |diff| {d_:.2e}"); assert d_ < 1e-6, nm
    Ef, Er = Z0[:, xi] - kf * Z0[:, yi], Z0[:, yi] - kr * Z0[:, xi]; Lf, Lr = (Ef * Z1[:, yi]).mean(0), (Er * Z1[:, xi]).mean(0)
    for hq in HQS:
        m_ = T[f"heritable_x_hq{hq}"].values & T[f"heritable_y_hq{hq}"].values
        if not m_.any(): P(f"check L (HQ {hq}): no heritable pairs, skipped"); continue   # [2026-11-26] TF -> TF test folder: no pair heritable at this HQ
        d_ = max(np.nanmax(np.abs(Lf[m_] - T[f"L_fw_hq{hq}"].values[m_])), np.nanmax(np.abs(Lr[m_] - T[f"L_rv_hq{hq}"].values[m_]))); P(f"check L (HQ {hq}): max |diff| {d_:.2e}"); assert d_ < 1e-6

    # 2. sigma_k: delete-one-clone jackknife over the 0 h clones with sisters (twins-only C and h, as the matched null)
    xa, ya = np.unique(xi), np.unique(yi); px, py = pd.Series(np.arange(len(xa)), index=xa)[xi].values, pd.Series(np.arange(len(ya)), index=ya)[yi].values
    def kstats(keep_):
        r_ = CTS_TW(X["T0"][keep_][:, xa].astype(float), X["T0"][keep_][:, ya].astype(float), CL["T0"][keep_], keys=["rho_s", "h_x", "h_y"])
        return r_["rho_s"][px, py], r_["h_x"][px, py], r_["h_y"][px, py]
    c0, hx0, hy0 = kstats(np.ones(len(CL["T0"]), bool))
    for a_, b_, nm in ((c0, T.C_0h, "C_0h"), (hy0, T.h0_y, "h0_y"), (hx0, T.h0_x, "h0_x")):
        d_ = np.nanmax(np.abs(a_ - b_.values)); P(f"check {nm} (twins only, all 0 h cells): max |diff| {d_:.2e}"); assert d_ < 1e-8, nm
    vc0 = pd.Series(CL["T0"]).value_counts(); sis = vc0.index[vc0 >= 2].to_numpy()
    if TEST_: sis = sis[:20]
    KF, KR = np.empty((len(sis), len(T))), np.empty((len(sis), len(T)))
    for j, c in enumerate(sis):
        c_, hx_, hy_ = kstats(CL["T0"] != c)
        with np.errstate(divide="ignore", invalid="ignore"): KF[j], KR[j] = c_ / hy_, c_ / hx_
        if j % 50 == 0: P(f"  sigma_k jackknife clone {j}/{len(sis)}")
    def jk_(A):
        A = np.where(np.isfinite(A), A, np.nan); n_ = np.isfinite(A).sum(0); return np.sqrt((n_ - 1) / n_ * np.nansum((A - np.nanmean(A, 0)) ** 2, 0))
    skf, skr = jk_(KF), jk_(KR); P("sigma_k done; median sigma_k fw", float(np.nanmedian(skf)))

    # 3. re-pairing (as rule (d)); RNG seed of the PDF / pipeline
    # [2026-11-24, user: "can you do it faster?"] FAST=1: same re-pairing statistics from ONE dense matrix product per draw instead of M x pairs products.
    # mean_c Z0[c, x] Zp[c, y] for every (x, y) = Z0[:, xs].T @ Zp[:, ys] / M; L_null(x -> y) = that - k_xy * mean_c Z0[c, y] Zp[c, y] (e = z_x - k z_y, k fixed),
    # reverse direction likewise. Same permutations (same RNG calls) as the loop below -> same counts up to float rounding. Old loop kept (FAST unset).
    FAST = os.environ.get("FAST") == "1"
    TOL = float(os.environ.get("TOL", "0"))   # [2026-11-24] ties: with sparse genes many shuffles equal the observed statistic exactly; the >= then depends on float rounding. TOL = 1e-12 counts them (default 0 = as before)

    def repair_fast(xi_, yi_, kf_, kr_, obs_, nd, rng, label):
        xs, ys = np.unique(xi_), np.unique(yi_); mx = pd.Series(np.arange(len(xs)), index=xs)[xi_].values; my = pd.Series(np.arange(len(ys)), index=ys)[yi_].values
        cols = np.unique(np.r_[xs, ys]); pos = pd.Series(np.arange(len(cols)), index=cols); cx, cy = pos[xs].values, pos[ys].values
        Z1s, Z0xs, Z0ys = Z1[:, cols], Z0[:, xs], Z0[:, ys]; g_ = {k: np.zeros(len(xi_), np.int64) for k in ("f", "r", "Lf", "Lr")}; q_ = {k: np.zeros(len(xi_)) for k in g_}
        gs_ = {k: np.zeros(len(xi_), np.int64) for k in g_}; q1_ = {k: np.zeros(len(xi_)) for k in g_}   # [2026-11-24 ranks] signed counts (null >= obs) and null sums
        for d in range(nd):
            Zp = Z1s[rng.permutation(M)]; px, py = Zp[:, cx], Zp[:, cy]
            Af, Ar = (Z0xs.T @ py) / M, (Z0ys.T @ px) / M; Sy, Sx = (Z0ys * py).mean(0), (Z0xs * px).mean(0)
            f_, r_ = Af[mx, my], Ar[my, mx]; nul = {"f": f_, "r": r_, "Lf": f_ - kf_ * Sy[my], "Lr": r_ - kr_ * Sx[mx]}
            for k_n, v_n in nul.items(): g_[k_n] += np.abs(v_n) >= np.abs(obs_[k_n]) - TOL; q_[k_n] += v_n * v_n; gs_[k_n] += v_n >= obs_[k_n] - TOL; q1_[k_n] += v_n
            if d % max(nd // 10, 1) == 0: P(f"  {label} {d}/{nd} (fast)")
        return g_, q_, gs_, q1_

    RNG = np.random.default_rng(20261119); ge = {k: np.zeros(len(T), np.int64) for k in ("f", "r", "Lf", "Lr")}; Z0x, Z0y = Z0[:, xi], Z0[:, yi]
    s2 = {k: np.zeros(len(T)) for k in ge}; obs = {"f": f_d, "r": r_d, "Lf": Lf, "Lr": Lr}; ges = {k: np.zeros(len(T), np.int64) for k in ge}; s1 = {k: np.zeros(len(T)) for k in ge}
    if FAST: ge, s2, ges, s1 = repair_fast(xi, yi, kf, kr, obs, DRAWS, RNG, "re-pairing draw")
    for d in range(0 if FAST else DRAWS):
        Zp = Z1[RNG.permutation(M)]; zy, zx = Zp[:, yi], Zp[:, xi]
        nul = {"f": (Z0x * zy).mean(0), "r": (Z0y * zx).mean(0), "Lf": (Ef * zy).mean(0), "Lr": (Er * zx).mean(0)}
        for k_n, v_n in nul.items(): ge[k_n] += np.abs(v_n) >= np.abs(obs[k_n]) - TOL; s2[k_n] += v_n * v_n; ges[k_n] += v_n >= obs[k_n] - TOL; s1[k_n] += v_n
        if d % 2000 == 0: P(f"  re-pairing draw {d}/{DRAWS}")
    vp_ = lambda A: (A * A).mean(0) - A.mean(0) ** 2
    for k_n, a_n, b_n in (("f", Z0x, Z1[:, yi]), ("Lf", Ef, Z1[:, yi])):
        P(f"scramble check {k_n}: null SD / exact SD median {np.nanmedian(np.sqrt(s2[k_n] / DRAWS) / np.sqrt(vp_(a_n) * vp_(b_n) / (M - 1))):.4f} (must be ~1)")
    # pp = {k: (1 + v_) / (DRAWS + 1) for k, v_ in ge.items()}   # [2026-11-23 night replaced: refinement, user "yes"]
    # [2026-11-23 night, user: "yes" (refinement)] BH floor cliff: with DRAWS re-pairings the smallest p is 1 / (DRAWS + 1) and the joint BH over ~55k tests
    # needs ~55 tests at that floor before any passes. Refinement: every pair whose re-pairing count (rho_dag or L, either direction) is <= REFINE_MAX gets
    # RDRAWS more re-pairings (own RNG); its p = (1 + count over all draws) / (DRAWS + RDRAWS + 1). Other pairs keep the first-pass p.
    REFINE_MAX = int(os.environ.get("REFINE_MAX", "10")); RDRAWS = 2000 if TEST_ else int(os.environ.get("RDRAWS", "200000"))
    # R_ = np.flatnonzero(np.minimum.reduce([ge[k] for k in ge]) <= REFINE_MAX); ndr = np.full(len(T), DRAWS)
    # [2026-12-03 HTARGET] a NaN statistic (direction into an h = 0 gene) has count 0 and would trigger refinement: only finite statistics decide (all finite -> as before)
    R_ = np.flatnonzero(np.minimum.reduce([np.where(np.isfinite(obs[k]), ge[k], np.iinfo(np.int64).max) for k in ge]) <= REFINE_MAX); ndr = np.full(len(T), DRAWS)
    P(f"refinement: {len(R_)} pairs with a re-pairing count <= {REFINE_MAX} (any of rho_dag / L, fw / rv) -> {RDRAWS} more re-pairings")
    if len(R_):
        RNG2 = np.random.default_rng(20261124); g2 = {k: np.zeros(len(R_), np.int64) for k in ge}; g2s = {k: np.zeros(len(R_), np.int64) for k in ge}
        xr, yr = xi[R_], yi[R_]; Z0xr, Z0yr, Efr, Err = Z0x[:, R_], Z0y[:, R_], Ef[:, R_], Er[:, R_]; obr = {k: v[R_] for k, v in obs.items()}
        if FAST: g2, _, g2s, _ = repair_fast(xr, yr, kf[R_], kr[R_], obr, RDRAWS, RNG2, "refinement draw")
        for d in range(0 if FAST else RDRAWS):
            Zp = Z1[RNG2.permutation(M)]; zy, zx = Zp[:, yr], Zp[:, xr]
            nul = {"f": (Z0xr * zy).mean(0), "r": (Z0yr * zx).mean(0), "Lf": (Efr * zy).mean(0), "Lr": (Err * zx).mean(0)}
            for k_n, v_n in nul.items(): g2[k_n] += np.abs(v_n) >= np.abs(obr[k_n]) - TOL; g2s[k_n] += v_n >= obr[k_n] - TOL
            if d % 20000 == 0: P(f"  refinement draw {d}/{RDRAWS}")
        for k in ge: ge[k][R_] += g2[k]; ges[k][R_] += g2s[k]
        ndr[R_] = DRAWS + RDRAWS
    pp = {k: (1 + v_) / (ndr + 1) for k, v_ in ge.items()}
    T["repairing_draws"] = ndr; T["refined"] = ndr > DRAWS
    # [2026-11-24, user: "save the rank of all shuffles - we can later on try to match the direction based on twinfer calls"] per pair and statistic (rho_dag / L, fw / rv):
    #   n_ge_abs_* = number of re-pairings (incl. refinement) with |null| >= |obs| (what p is built from); n_ge_signed_* = number with null >= obs (signed);
    #   rank_ge_* = (1 + n_ge_signed) / (repairing_draws + 1) (one-sided: share of shuffles at or above the observed value; small = observed is high);
    #   null_mean_* / null_sd_* = moments over the first-pass shuffles (DRAWS). n_ge_* count ties (TOL).
    for k_, nm_ in (("f", "rho_dag_fw"), ("r", "rho_dag_rv"), ("Lf", "L_fw"), ("Lr", "L_rv")):
        T[f"n_ge_abs_{nm_}"] = ge[k_]; T[f"n_ge_signed_{nm_}"] = ges[k_]; T[f"rank_ge_{nm_}"] = (1 + ges[k_]) / (ndr + 1)
        mu_ = s1[k_] / DRAWS; T[f"null_mean_{nm_}"] = mu_; T[f"null_sd_{nm_}"] = np.sqrt(np.maximum(s2[k_] / DRAWS - mu_ ** 2, 0))
    at_floor = {k: int(((ge[k] == 0) & (ndr > DRAWS)).sum()) for k in ge}; P(f"after refinement: pairs still at the new floor (count 0 of {DRAWS + RDRAWS}): {at_floor}")
    sLf, sLr = np.sqrt(vp_(Ef) * vp_(Z1[:, yi]) / (M - 1) + sy_d ** 2 * skf ** 2), np.sqrt(vp_(Er) * vp_(Z1[:, xi]) / (M - 1) + sx_d ** 2 * skr ** 2)
    pLf, pLr = np.maximum(pp["Lf"], 2 * norm.sf(np.abs(Lf) / sLf)), np.maximum(pp["Lr"], 2 * norm.sf(np.abs(Lr) / sLr))
    T["k_fw"], T["k_rv"], T["sigma_k_fw"], T["sigma_k_rv"], T["L_fw"], T["L_rv"] = kf, kr, skf, skr, Lf, Lr
    T["p_rho_dag_fw"], T["p_rho_dag_rv"], T["p_L_fw"], T["p_L_rv"] = pp["f"], pp["r"], pLf, pLr
    # [2026-11-23 night, user: "yes so test that"] components of p_L, to separate the shuffles from sigma_k and var(e):
    #   p_L_perm = pure L re-pairing p; p_L_normal_noSk = normal p with sigma_L^2 = V_e V' / (M - 1) (no sigma_k); p_L_normal = with sigma_k (as used);
    #   sd_L_exact = sqrt(V_e V' / (M - 1)) (exact re-pairing SD of L); sd_L_formula = 1 / sqrt(M - 1) (our z_L); var_e = V_e
    for d_, E_, Zy_, Lx_, sL_ in (("fw", Ef, Z1[:, yi], Lf, sLf), ("rv", Er, Z1[:, xi], Lr, sLr)):
        sdx = np.sqrt(vp_(E_) * vp_(Zy_) / (M - 1))
        T[f"p_L_perm_{d_}"] = pp["L" + ("f" if d_ == "fw" else "r")]; T[f"p_L_normal_noSk_{d_}"] = 2 * norm.sf(np.abs(Lx_) / sdx)
        T[f"p_L_normal_{d_}"] = 2 * norm.sf(np.abs(Lx_) / sL_); T[f"sd_L_exact_{d_}"] = sdx; T[f"var_e_{d_}"] = vp_(E_)
    T["sd_L_formula"] = 1 / np.sqrt(M - 1)
    T["p_dir_fw"] = np.where(np.sign(f_d) == np.sign(Lf), np.maximum(pp["f"], pLf), 1.); T["p_dir_rv"] = np.where(np.sign(r_d) == np.sign(Lr), np.maximum(pp["r"], pLr), 1.)
    if HTARGET:   # [2026-12-03] direction into an h = 0 gene: k = C_0h / 0 is undefined -> NaN (not the sign-rule 1); rho_dag p kept (needs no k)
        for d_, nh_ in (("fw", ~(T.h0_y.values > 0)), ("rv", ~(T.h0_x.values > 0))):
            for c_ in ("p_dir", "p_L", "p_L_perm", "p_L_normal", "p_L_normal_noSk", "k", "sigma_k", "L", "sd_L_exact", "var_e"): T.loc[nh_, f"{c_}_{d_}"] = np.nan
        P(f"HTARGET: untestable directions set to NaN: fw {int((T.h0_y <= 0).sum())}, rv {int((T.h0_x <= 0).sum())}")
    # T.drop(columns=[c for c in T.columns if c.startswith("L_fw_hq") or c.startswith("L_rv_hq")]).to_csv(f"{OUT}/pairs.csv.gz", index=False, compression="gzip")   # [2026-12-02 replaced: PFILE (chunk files)]
    T.drop(columns=[c for c in T.columns if c.startswith("L_fw_hq") or c.startswith("L_rv_hq")]).to_csv(f"{OUT}/{PFILE}", index=False, compression="gzip")
    if EXTRA05: P(f"EXTRA05: wrote {len(T)} pairs to {OUT}/pairs.csv.gz; BH and draws in matched_null_pdf_rule_combine_hq005.py"); sys.exit(0)
    if NODRAWS: P(f"NODRAWS: wrote {len(T)} pairs to {OUT}/{PFILE}; no draws"); sys.exit(0)
    PF, PR = np.nan_to_num(T.p_dir_fw.values, nan=1.), np.nan_to_num(T.p_dir_rv.values, nan=1.)

    def calls_bh(rows):   # PDF call (BH over both directions of 'rows'): first = x -> y passes, target = y -> x passes
        n = len(rows); q = bh(np.r_[PF[rows], PR[rows]]); return q[:n] <= FDR, q[n:] <= FDR

    # 4. draws, set level, per TF, widespread
    rng = np.random.default_rng(20261123); SL, PT, WS, LO = [], [], [], []
    for hq in HQS:
        hx, hy = T[f"heritable_x_hq{hq}"].values, T[f"heritable_y_hq{hq}"].values; iT = np.flatnonzero(isTF & hx & hy); TFS = sorted(set(T.x.values[iT]))
        dec = np.flatnonzero(T[f"cand_hq{hq}"].values & T.pass_stage1_15h.values & ~isTF & hx & hy); didx = {k: dec[v] for k, v in T.iloc[dec].groupby(["replaces_TF", "x"]).indices.items()}
        byTF = {t: g.cand.values for t, g in CAND[CAND.hq == hq].groupby("TF")}
        # [2026-11-23 night, user: "no we changed that to do BH on everything"] ONE BH per HQ over both directions of ALL tested pairs (TF set + every stand-in
        # pair), as the PDF; each pair's call is then fixed and a draw counts the calls of the stand-ins it picks.
        allr = np.r_[iT, dec]; CF, CR = np.zeros(len(T), bool), np.zeros(len(T), bool); CF[allr], CR[allr] = calls_bh(allr)
        calls = lambda rows: (CF[rows], CR[rows])   # noqa: E731 (per-set BH replaced by the joint BH above)
        P(f"HQ {hq}: joint BH over {len(allr)} pairs x 2 directions: first {int(CF[allr].sum())}, target {int(CR[allr].sum())}")
        tf_of = T.x.values[iT]; f_, r_ = calls(iT); tf_first = {t: int(f_[tf_of == t].sum()) for t in TFS}; tf_target = {t: int(r_[tf_of == t].sum()) for t in TFS}; tf_n = {t: int((tf_of == t).sum()) for t in TFS}
        nl_first, nl_target, slot = [], [], {t: [] for t in TFS}   # slot[t] = (first, target, pairs) of t's stand-in per draw
        for _ in range(NDRAW):
            used, pick = set(), []
            for t in TFS:
                c = [g for g in rng.permutation(byTF[t]) if g not in used]; g = c[0] if c else rng.choice(byTF[t]); used.add(g); pick.append((t, g))
            segs = [didx.get(k, np.array([], int)) for k in pick]; rows = np.concatenate(segs).astype(int); cf, cr = calls(rows) if len(rows) else (np.array([], bool),) * 2
            nl_first.append(int(cf.sum())); nl_target.append(int(cr.sum())); o = 0
            for (t, g), s_ in zip(pick, segs): slot[t].append((int(cf[o:o + len(s_)].sum()), int(cr[o:o + len(s_)].sum()), len(s_))); o += len(s_)
        nf, nt = np.array(nl_first), np.array(nl_target); TFf, TFt = sum(tf_first.values()), sum(tf_target.values())
        SL.append(dict(hq=hq, TFs=len(TFS), TF_pairs=len(iT), TF_first=TFf, TF_target=TFt, null_first_median=np.median(nf), null_first_hi=np.percentile(nf, 97.5),
                       null_target_median=np.median(nt), p_first=(1 + (nf >= TFf).sum()) / (1 + NDRAW), p_net=(1 + ((nf - nt) >= (TFf - TFt)).sum()) / (1 + NDRAW)))
        P(f"HQ {hq} set level: TF {TFf}/{TFt} of {len(iT)} pairs vs null median {np.median(nf):.0f}/{np.median(nt):.0f} (97.5 % {np.percentile(nf, 97.5):.0f}), p first {SL[-1]['p_first']:.4f}, p net {SL[-1]['p_net']:.4f}")
        for t in TFS:
            s_ = np.array(slot[t], float); rate = np.where(s_[:, 2] > 0, s_[:, 0] / np.maximum(s_[:, 2], 1), np.nan)
            PT.append(dict(hq=hq, TF=t, TF_pairs=tf_n[t], TF_first=tf_first[t], TF_target=tf_target[t], TF_first_rate=tf_first[t] / tf_n[t],
                           null_first_median=np.median(s_[:, 0]), null_first_hi=np.percentile(s_[:, 0], 97.5), null_target_median=np.median(s_[:, 1]), null_pairs_median=np.median(s_[:, 2]),
                           null_first_rate_mean=np.nanmean(rate), D=tf_first[t] / tf_n[t] - np.nanmean(rate),
                           p_TF=(1 + (s_[:, 0] >= tf_first[t]).sum()) / (1 + NDRAW),
                           p_TF_rate=(1 + (rate[np.isfinite(rate)] >= tf_first[t] / tf_n[t]).sum()) / (1 + np.isfinite(rate).sum()),   # draws where the stand-in has no pair dropped
                           draws_with_pairs=int(np.isfinite(rate).sum())))
        pt = pd.DataFrame([r for r in PT if r["hq"] == hq]); D = pt.D.values; nz = D[D != 0]
        WS.append(dict(hq=hq, TFs=len(pt), D_pos=int((D > 0).sum()), D_neg=int((D < 0).sum()), sign_p=binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else np.nan,
                       wilcoxon_p=wilcoxon(nz).pvalue if len(nz) > 5 else np.nan, median_D=np.median(D),
                       TFs_p_le_0p05=int((pt.p_TF_rate <= 0.05).sum()), binom_p=binomtest(int((pt.p_TF_rate <= 0.05).sum()), len(pt), 0.05, alternative="greater").pvalue))
        P(f"HQ {hq} widespread: D > 0 in {WS[-1]['D_pos']}/{len(pt)} TFs (sign p {WS[-1]['sign_p']:.3g}, Wilcoxon p {WS[-1]['wilcoxon_p']:.3g}); TFs with p_TF <= 0.05: {WS[-1]['TFs_p_le_0p05']} (binom p {WS[-1]['binom_p']:.3g})")
        print(pt[["TF", "TF_pairs", "TF_first", "TF_target", "null_first_median", "null_first_hi", "D", "p_TF", "p_TF_rate"]].round(4).to_string(index=False), flush=True)
        for t in TFS:   # leave one TF out: set-level first calls without t vs the same draws without t's slot
            TFf_ = TFf - tf_first[t]; nf_ = nf - np.array([s[0] for s in slot[t]])
            LO.append(dict(hq=hq, left_out=t, TF_first=TFf_, null_first_median=np.median(nf_), p_first=(1 + (nf_ >= TFf_).sum()) / (1 + NDRAW)))
        print(pd.DataFrame([r for r in LO if r["hq"] == hq]).round(4).to_string(index=False), flush=True)
    pd.DataFrame(SL).to_csv(f"{OUT}/set_level.csv", index=False); pd.DataFrame(PT).to_csv(f"{OUT}/per_tf.csv", index=False)
    pd.DataFrame(WS).to_csv(f"{OUT}/widespread.csv", index=False); pd.DataFrame(LO).to_csv(f"{OUT}/leave_one_out.csv", index=False)
    json.dump(dict(DRAWS=DRAWS, NDRAW=NDRAW, HQS=HQS, seed_repairing=20261119, seed_draws=20261123, seed_refine=20261124, RDRAWS=RDRAWS, REFINE_MAX=REFINE_MAX, refined_pairs=int(len(R_)), M=int(M), sister_clones=len(sis), BH="joint over all tested pairs per HQ", test=TEST_), open(f"{OUT}/settings.json", "w"), indent=1)
    P("wrote", OUT)
