#!/usr/bin/env python3
"""Pair table of ONE-WAY ChIP TF -> TF edges (any-cell list) with every statistic the PDF direction rule needs, no heritability filter. NOT FINAL.
[2026-11-26, user: "how does twinfer do on inferring tf-tf edges"; "do a TF-TF no heritability filter run"; "but also store the heritability to be filtered later"]
Edges   : yscher's any-cell ChIP-Atlas list (candidates_endo2_T15_all_anycell_std.tsv, READ ONLY). Both genes Lambert TFs in the pipeline universe (detected
          >= 5 % at 0 h and 15 h), x != y. ONE-WAY = x binds y, y does not bind x although y is itself profiled (y is a regulator somewhere in the file)
          -> oriented x -> y (x = binder = ChIP direction). As tf_tf_chip_orientation.py (2026-11-23).
Stats   : as matched_null_twinfer_grnboost2.py (new package): s15_rho / s15_z_rho at 15 h with singletons (Stage I: |s15_z_rho| >= z* of the any-cell TF set);
          C_0h = tw0_rho_s (twins only); h0 (twins only, all universe genes) and q_h0 = BH over genes of P(Z > h / s) -> stored for filtering later
          (no filter here); rho_dag_fw / rv, self_x / self_y (clone z of sections 1-2); tw15_p_rho_Delta / z_rho_Delta / n_eff (exact variance, twins only,
          Stage II gate) for the Stage I pairs only (NaN otherwise); heritable_*_hq0.1/0.05, L_*_hq0.1/0.05 and cand_hq* columns so that
          matched_null_pdf_rule_per_tf.py can read the folder (FOLDER=<this folder>, TFONLY=1, QMAX=0.5, HPOS=1, NODRAWS=1).
Checks  : sections 1-3 of random_standins_L_grnboost2.py (414 heritable, TF set L 36 / 3); twins-only h of the universe equals the matched null's
          (h_new_vs_old.csv of matched_null_20261122_newpkg_anycell) ; z* = the any-cell TF set's.
Output  : analysis_data/hpsc_cross_correlation/tftf_oneway_anycell_20261126[_test]/all_pairs.csv.gz
env     : TEST=1 (first 3 binding TFs, folder _test)
"""
import functools, inspect, json, os, sys, time
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    TEST_ = os.environ.get("TEST") == "1"
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX"): os.environ.pop(k_, None)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_czs.clone_twin_stats_matrix).parameters:
        _czs.clone_twin_stats_matrix = functools.partial(_czs.clone_twin_stats_matrix, variance="package", include_singletons=True); print("pinned (sections 1-3 validation)", flush=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics"); assert "# 3. TF set and checks" in src[:cut]
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, use, Z0, Z1, M, P, N, LAMBERT ...
    from scipy.stats import norm
    from twinfer.inference.covariance_decomposition_z_scores import benjamini_hochberg as bh_
    assert (Q.call_L == "first leads").sum() == 36 and (Q.call_L == "target leads").sum() == 3
    OUT = f"{N}/tftf_oneway_anycell_20261126{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True)
    CTS_TW = functools.partial(_ORIG, variance="package", include_singletons=False); CTS_S1 = functools.partial(_ORIG, variance="package", include_singletons=True)
    CTS_EX = functools.partial(_ORIG, include_singletons=False); assert _czs.DEFAULT_VARIANCE == "exact"
    # z* of the any-cell TF set (Stage I cut, as matched_null_twinfer_grnboost2.py LIST=anycell)
    _T = pd.read_csv(f"{N}/anycell_allstandins_repairing_noh/tested_pairs.csv.gz", usecols=["set", "z_rho_15h"], low_memory=False); zstar = _T[_T.set == "TF with its target"].z_rho_15h.abs().min(); del _T
    P("any-cell z* =", round(zstar, 4))
    # h at 0 h, twins only, every universe gene; q = BH over genes of the one-sided test (as the matched null) -> check against its saved table
    hv = np.zeros(len(use))
    for a in range(0, len(use), 1000): hv[a:a + 1000] = CTS_TW(X["T0"][:, a:a + 1000].astype(float), X["T0"][:, :1].astype(float), CL["T0"], keys=["h_x"])["h_x"].ravel()
    v_ = pd.Series(CL["T0"]).value_counts(); n2_ = v_[v_ >= 2].to_numpy(float); sxx_ = np.sqrt((1 / (n2_ * (n2_ - 1) / 2)).sum()) / len(n2_)
    h0 = pd.Series(hv, index=use); qh = pd.Series(bh_(norm.sf(hv / sxx_)), index=use)
    Hc = pd.read_csv(f"{N}/matched_null_20261122_newpkg_anycell/h_new_vs_old.csv", index_col="gene")
    assert np.allclose(Hc.h0_new.reindex(use).values, h0.values, atol=1e-10) and np.allclose(Hc.q_new.reindex(use).values, qh.values, atol=1e-10), "h / q differ from the matched null"
    P("check h0 / q_h0 = matched null: ok; genes with h = 0:", int((h0 == 0).sum()))
    # one-way TF -> TF edges
    Ch = pd.read_csv("/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv", sep="\t", header=None).iloc[:, :2]
    Ch.columns = ["x", "y"]; Ch = Ch.drop_duplicates(); prof = set(Ch.x); key = set(zip(Ch.x, Ch.y))
    istf = lambda s: s.str.upper().isin(LAMBERT)
    E = Ch[Ch.x.isin(uix.index) & Ch.y.isin(uix.index) & istf(Ch.x) & istf(Ch.y) & (Ch.x != Ch.y)]
    E = E[E.y.isin(prof) & ~pd.Series([(y, x) in key for x, y in zip(E.x, E.y)], index=E.index)].reset_index(drop=True)
    if TEST_: E = E[E.x.isin(sorted(E.x.unique())[:3])].reset_index(drop=True)
    P("one-way TF -> TF edges", len(E), "binding TFs", E.x.nunique(), "bound TFs", E.y.nunique())
    U = E.copy(); out = {}
    for x_, ix_ in U.groupby("x").indices.items():   # Stage I (with singletons, 15 h) and C_0h (twins only, 0 h)
        yy = uix[U.y.values[ix_]].values
        s15 = CTS_S1(X["T15"][:, [uix[x_]]].astype(float), X["T15"][:, yy].astype(float), CL["T15"], keys=["rho", "z_rho"])
        tw0 = CTS_TW(X["T0"][:, [uix[x_]]].astype(float), X["T0"][:, yy].astype(float), CL["T0"], keys=["rho_s"])
        for k_, v_ in (("s15_rho", s15["rho"]), ("s15_z_rho", s15["z_rho"]), ("C_0h", tw0["rho_s"])): out.setdefault(k_, np.full(len(U), np.nan))[ix_] = np.asarray(v_).ravel()
    for k_, v_ in out.items(): U[k_] = v_
    U["pass_stage1_15h"] = np.abs(U.s15_z_rho) >= zstar - 1e-9; P("Stage I:", int(U.pass_stage1_15h.sum()), "of", len(U))
    S1 = U[U.pass_stage1_15h]; ex = {}
    for x_, ix_ in S1.groupby("x").indices.items():   # Stage II statistics (exact variance, twins only) for the Stage I pairs
        yy = uix[S1.y.values[ix_]].values
        r_ = CTS_EX(X["T15"][:, [uix[x_]]].astype(float), X["T15"][:, yy].astype(float), CL["T15"], keys=["rho_Delta", "z_rho_Delta", "p_rho_Delta", "n_eff"])
        for k_, v_ in r_.items(): ex.setdefault(f"tw15_{k_}", np.full(len(S1), np.nan))[ix_] = np.asarray(v_).ravel()
    for k_, v_ in ex.items(): U[k_] = np.nan; U.loc[S1.index, k_] = v_
    xi, yi = uix[U.x].values, uix[U.y].values
    U["rho_dag_fw"], U["rho_dag_rv"] = (Z0[:, xi] * Z1[:, yi]).mean(0), (Z0[:, yi] * Z1[:, xi]).mean(0)
    U["self_x"], U["self_y"] = (Z0[:, xi] * Z1[:, xi]).mean(0), (Z0[:, yi] * Z1[:, yi]).mean(0)
    U["h0_x"], U["h0_y"], U["q_h0_x"], U["q_h0_y"] = h0[U.x].values, h0[U.y].values, qh[U.x].values, qh[U.y].values   # stored, not filtered
    U["set"], U["replaces_TF"] = "TF with its target", U.x
    for hq in (0.1, 0.05):   # columns matched_null_pdf_rule_per_tf.py reads (L for its consistency check, as the matched null)
        hx_, hy_ = (U.q_h0_x <= hq).values, (U.q_h0_y <= hq).values; U[f"heritable_x_hq{hq}"], U[f"heritable_y_hq{hq}"], U[f"cand_hq{hq}"] = hx_, hy_, False
        with np.errstate(divide="ignore", invalid="ignore"): kf, kr = np.where(hy_, U.C_0h / U.h0_y, 0.), np.where(hx_, U.C_0h / U.h0_x, 0.)
        U[f"L_fw_hq{hq}"], U[f"L_rv_hq{hq}"] = U.rho_dag_fw - kf * U.self_y, U.rho_dag_rv - kr * U.self_x
    U.to_csv(f"{OUT}/all_pairs.csv.gz", index=False, compression="gzip")
    P(f"wrote {OUT}/all_pairs.csv.gz", U.shape, "| h > 0 both:", int(((U.h0_x > 0) & (U.h0_y > 0)).sum()), "| Stage I & h > 0:", int((U.pass_stage1_15h & (U.h0_x > 0) & (U.h0_y > 0)).sum()),
      "| Stage II (p < 0.05):", int((U.tw15_p_rho_Delta < 0.05).sum()))
