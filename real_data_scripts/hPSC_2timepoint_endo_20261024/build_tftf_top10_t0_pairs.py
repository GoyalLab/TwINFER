#!/usr/bin/env python3
"""[2026-12-03, copy of build_network_node_allpairs.py, user (top-10 TF network): "what if you looked at top co-expressed at t0"]  NOT FINAL.
TFs   : rank the ChIP TF-TF pairs (one-way file tftf_oneway_anycell_20261126 + two-way file tftf_twoway_anycell_20261203, the set ranked at 15 h for the
        top-20 / top-10 networks) by |s0_rho| = package rho at 0 h WITH singletons (same call as s15_rho, X at 0 h), keeping pairs with |s0_z_rho| >= z*
        (the 15 h Stage I cut, 3.0522); take the first 10 distinct TFs down that ranking.
Pairs : all 45 pairs of those 10 (x < y alphabetically), every statistic of build_network_node_allpairs.py + s0_rho / s0_z_rho.
Output: analysis_data/hpsc_cross_correlation/tftf_top10_t0_20261203/{all_pairs.csv.gz, t0_ranking_top50.csv, top10_tfs_t0.csv}
Direction: FOLDER=tftf_top10_t0_20261203 TFONLY=1 QMAX=0.5 HPOS=1 NODRAWS=1 OUTTAG=_q05hpos FAST=1 python matched_null_pdf_rule_per_tf.py (SLURM)
[docstring of build_network_node_allpairs.py below kept as it was]
[2026-12-03, copy of build_tf15_allgene_targets.py, user (all-gene top-2 network): "but none of the non-TF. non-TF are called?" -> "yes test - when I
 said all, I mean all (regardless of TF status)"]  NOT FINAL.
Nodes : the 15 TFs + the top-2 targets per TF picked from EVERY gene (TFs and exclusion list B included, ChIP or not) in tf15_allgene_targets_20261203:
        co-expression = top 2 by |s15_rho| among Stage I; TwINFER = top 2 by |tw15_z_rho_Delta| among Stage I with |z_rho_Delta| > 1.96. Union of both panels.
Pairs : EVERY unordered pair of nodes (TF-TF, TF-target, target-target); orientation x = TF of the 15 when exactly one is, else alphabetical (the direction
        rule tests both directions). Columns in_coexpression / in_twinfer = both genes are nodes of that panel; picked_coexpression / picked_twinfer = the
        pair is a top-2 pick; chip_xy / chip_yx = any-cell ChIP list has x binds y / y binds x. Statistics as below (same code).
Check : pairs with x among the 15 TFs equal tf15_allgene_targets_20261203/all_pairs.csv.gz (same functions).
Output: analysis_data/hpsc_cross_correlation/network_node_allpairs_20261203/all_pairs.csv.gz (+ nodes.csv)
Direction: FOLDER=network_node_allpairs_20261203 TFONLY=1 QMAX=0.5 HPOS=1 NODRAWS=1 OUTTAG=_q05hpos FAST=1 python matched_null_pdf_rule_per_tf.py
[docstring of build_tf15_allgene_targets.py below kept as it was]
[2026-12-03, copy of build_tftf_oneway_pairs.py, user (after the top-2-targets network): "what happens if you check for all edges - chip and non-chip.
 so any edge is possible"] The 15 TFs of the 20-pair TF-TF network x EVERY gene of the pipeline universe (detected >= 5 % at 0 h and 15 h), x != y,
 ChIP or not (column chip = the any-cell ChIP list has x binds y). CHANGED vs the one-way script: pair selection, output folder, Stage II also returns
 rho / rho_s / z_rho_s (shared part), check vs the matched-null file for the ChIP pairs. NOT FINAL.
Output: analysis_data/hpsc_cross_correlation/tf15_allgene_targets_20261203/all_pairs.csv.gz
[one-way docstring below kept as it was]
Pair table of ONE-WAY ChIP TF -> TF edges (any-cell list) with every statistic the PDF direction rule needs, no heritability filter. NOT FINAL.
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
import functools, inspect, itertools, json, os, sys, time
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
    # OUT = f"{N}/tftf_oneway_anycell_20261126{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True)
    # OUT = f"{N}/tf15_allgene_targets_20261203{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True)
    # OUT = f"{N}/network_node_allpairs_20261203{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True)
    OUT = f"{N}/tftf_top10_t0_20261203{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True)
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
    # E = E[E.y.isin(prof) & ~pd.Series([(y, x) in key for x, y in zip(E.x, E.y)], index=E.index)].reset_index(drop=True)   # one-way selection
    TF15 = ["HAND1", "MSX2", "FOXO1", "TBX3", "MESP1", "ZEB2", "TCF4", "HES1", "SOX17", "PRDM1", "FOXA2", "GATA6", "GATA4", "POU5F1", "NANOG"]   # tf_network_top20_pairs.py
    assert all(t in uix.index for t in TF15)
    # E = pd.DataFrame([(x, y) for x in TF15 for y in use if y != x], columns=["x", "y"])
    # E["chip"] = [(x, y) in key for x, y in zip(E.x, E.y)]
    # if TEST_: E = E[E.x.isin(TF15[:2])].reset_index(drop=True)
    # [top-10 at 0 h] node-pair selection of build_network_node_allpairs.py replaced:
    # AG = pd.read_csv(f"{N}/tf15_allgene_targets_20261203/all_pairs.csv.gz", low_memory=False)   # 15 TFs x every gene (build_tf15_allgene_targets.py)
    # S_ = AG[AG.pass_stage1_15h]
    # pk = {"coexpression": S_.assign(k=S_.s15_rho.abs()).sort_values(["x", "k"], ascending=[True, False]).groupby("x").head(2),
    #       "twinfer": S_[S_.tw15_z_rho_Delta.abs() > 1.96].assign(k=lambda t: t.tw15_z_rho_Delta.abs()).sort_values(["x", "k"], ascending=[True, False]).groupby("x").head(2)}
    # assert all(len(v) == 30 for v in pk.values())
    # nodes = {pn: set(TF15) | set(v.y) for pn, v in pk.items()}; ALLN = sorted(nodes["coexpression"] | nodes["twinfer"])
    # pd.DataFrame({"gene": ALLN, "is_TF15": [g in TF15 for g in ALLN], "is_TF": pd.Index(ALLN).str.upper().isin(LAMBERT),
    #               "in_coexpression": [g in nodes["coexpression"] for g in ALLN], "in_twinfer": [g in nodes["twinfer"] for g in ALLN]}).to_csv(f"{OUT}/nodes.csv", index=False)
    # orient = lambda a, b: (a, b) if (a in TF15) > (b in TF15) else (b, a) if (b in TF15) > (a in TF15) else tuple(sorted((a, b)))
    # E = pd.DataFrame(sorted({orient(a, b) for i, a in enumerate(ALLN) for b in ALLN[i + 1:]}), columns=["x", "y"])
    # E["chip_xy"], E["chip_yx"] = [(x, y) in key for x, y in zip(E.x, E.y)], [(y, x) in key for x, y in zip(E.x, E.y)]; E["chip"] = E.chip_xy
    # for pn in pk:
    #     E[f"in_{pn}"] = E.x.isin(nodes[pn]) & E.y.isin(nodes[pn]); kk = set(zip(pk[pn].x, pk[pn].y)) | set(zip(pk[pn].y, pk[pn].x))
    #     E[f"picked_{pn}"] = [(x, y) in kk for x, y in zip(E.x, E.y)]
    # assert E.picked_coexpression.sum() == len(set(map(frozenset, zip(pk["coexpression"].x, pk["coexpression"].y)))) and E.picked_twinfer.sum() == len(set(map(frozenset, zip(pk["twinfer"].x, pk["twinfer"].y))))
    W_ = pd.concat([pd.read_csv(f"{N}/tftf_oneway_anycell_20261126/all_pairs.csv.gz", usecols=["x", "y"]).assign(chip_set="one-way"),
                    pd.read_csv(f"{N}/tftf_twoway_anycell_20261203/all_pairs.csv.gz", usecols=["x", "y"]).assign(chip_set="two-way")], ignore_index=True)
    assert not W_.duplicated(["x", "y"]).any()
    s0 = {}
    for x_, ix_ in W_.groupby("x").indices.items():   # rho at 0 h with singletons (as s15_rho at 15 h)
        r_ = CTS_S1(X["T0"][:, [uix[x_]]].astype(float), X["T0"][:, uix[W_.y.values[ix_]].values].astype(float), CL["T0"], keys=["rho", "z_rho"])
        for k_, v_ in (("s0_rho", r_["rho"]), ("s0_z_rho", r_["z_rho"])): s0.setdefault(k_, np.full(len(W_), np.nan))[ix_] = np.asarray(v_).ravel()
    for k_, v_ in s0.items(): W_[k_] = v_
    W_ = W_[W_.s0_z_rho.abs() >= zstar - 1e-9].assign(a=lambda t: t.s0_rho.abs()).sort_values("a", ascending=False).reset_index(drop=True)
    P("ChIP TF-TF pairs passing the cut at 0 h:", len(W_)); W_.head(50).to_csv(f"{OUT}/t0_ranking_top50.csv", index=False)
    TOP = []
    for x_, y_ in zip(W_.x, W_.y):
        for g_ in (x_, y_):
            if g_ not in TOP: TOP.append(g_)
        if len(TOP) >= 10: break
    assert len(TOP) == 10; pd.DataFrame({"tf": TOP}).to_csv(f"{OUT}/top10_tfs_t0.csv", index=False); P("top 10 TFs at 0 h:", TOP)
    E = pd.DataFrame(sorted(itertools.combinations(sorted(TOP), 2)), columns=["x", "y"])
    E["chip_xy"], E["chip_yx"] = [(x, y) in key for x, y in zip(E.x, E.y)], [(y, x) in key for x, y in zip(E.x, E.y)]; E["chip"] = E.chip_xy
    # if TEST_: E = pd.concat([E[~E.x.isin(TF15)].head(30), E[E.x.isin(TF15)].head(30)]).reset_index(drop=True)   # both kinds, so the check runs
    if TEST_: E = E.head(10).reset_index(drop=True)
    # P("nodes", len(ALLN), {pn: len(v) for pn, v in nodes.items()}, "| node pairs", len(E), "| with a TF of the 15:", int(E.x.isin(TF15).sum()))
    P("pairs", len(E), "| with x among the 15 TFs of the 15 h network:", int(E.x.isin(TF15).sum()))
    # P("one-way TF -> TF edges", len(E), "binding TFs", E.x.nunique(), "bound TFs", E.y.nunique())
    P("TF x all-gene pairs", len(E), "TFs", E.x.nunique(), "genes", E.y.nunique(), "| ChIP pairs", int(E.chip.sum()))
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
        r_ = CTS_EX(X["T15"][:, [uix[x_]]].astype(float), X["T15"][:, yy].astype(float), CL["T15"], keys=["rho", "rho_s", "z_rho_s", "rho_Delta", "z_rho_Delta", "p_rho_Delta", "n_eff"])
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
    # check: pairs with x among the 15 TFs equal the tf15 all-gene file (same functions; Monte Carlo p for n_eff < 20 -> tol 0.01)
    AG = pd.read_csv(f"{N}/tf15_allgene_targets_20261203/all_pairs.csv.gz", low_memory=False)   # [top-10 at 0 h] still the check reference
    m_ = U[U.x.isin(TF15)].merge(AG, on=["x", "y"], suffixes=("", "_r")); assert len(m_) == int(U.x.isin(TF15).sum()), "TF pairs missing in the all-gene file"
    for c_ in ("s15_rho", "s15_z_rho", "C_0h", "rho_dag_fw", "rho_dag_rv", "h0_y", "q_h0_y"): assert np.allclose(m_[c_], m_[c_ + "_r"], atol=1e-8, equal_nan=True), c_
    assert (m_.pass_stage1_15h == m_.pass_stage1_15h_r).all()
    for c_ in ("tw15_z_rho_Delta", "tw15_z_rho_s", "tw15_n_eff"): assert np.allclose(m_[c_], m_[c_ + "_r"], atol=1e-8, equal_nan=True), c_
    assert np.allclose(m_.tw15_p_rho_Delta.fillna(-1), m_.tw15_p_rho_Delta_r.fillna(-1), atol=np.where(m_.tw15_n_eff.fillna(99) >= 20, 1e-8, 0.01)), "p_rho_Delta"
    P("check vs tf15 all-gene file:", len(m_), "TF pairs equal")
    if False:   # [this copy] the matched-null check of build_tf15_allgene_targets.py (not these pairs) (same package functions; Monte Carlo p for n_eff < 20 -> tol 0.01)
        cols_ = ["x", "y", "set", "s15_rho", "s15_z_rho", "tw15_z_rho_Delta", "tw15_p_rho_Delta", "tw15_n_eff", "tw15_z_rho_s"]
        R_ = pd.concat([c[c.x.isin(TF15) & (c.set == "TF with its target")] for c in pd.read_csv(f"{N}/matched_null_20261122_newpkg_anycell/all_pairs.csv.gz", usecols=cols_, chunksize=250_000, low_memory=False)])
        m_ = U.merge(R_, on=["x", "y"], suffixes=("", "_r")); assert len(m_) == len(R_) and m_.chip.all() and m_.pass_stage1_15h.all(), (len(m_), len(R_))
        # assert int((U.chip & U.pass_stage1_15h).sum()) == len(R_), "Stage I ChIP pairs != matched-null rows"   # failed: more here (see extra file)
        xk_ = set(zip(R_.x, R_.y)); X_ = U[U.chip & U.pass_stage1_15h & ~pd.Series([(x, y) in xk_ for x, y in zip(U.x, U.y)], index=U.index)]
        X_.to_csv(f"{OUT}/chip_stage1_not_in_matched_null.csv", index=False)
        P("Stage I ChIP pairs here", int((U.chip & U.pass_stage1_15h).sum()), "| matched-null rows", len(R_), "| extra here", len(X_), X_.x.value_counts().to_dict())
        for c_ in ("s15_rho", "s15_z_rho", "tw15_z_rho_Delta", "tw15_n_eff", "tw15_z_rho_s"): assert np.allclose(m_[c_], m_[c_ + "_r"], atol=1e-8), c_
        assert np.allclose(m_.tw15_p_rho_Delta, m_.tw15_p_rho_Delta_r, atol=np.where(m_.tw15_n_eff >= 20, 1e-8, 0.01)), "p_rho_Delta"
        P("check vs matched-null file:", len(m_), "Stage I ChIP pairs equal")
    U = U.merge(pd.concat([W_[["x", "y", "s0_rho", "s0_z_rho"]], W_[["y", "x", "s0_rho", "s0_z_rho"]].rename(columns={"y": "x", "x": "y"})]).drop_duplicates(["x", "y"]), on=["x", "y"], how="left")
    _m = U.s0_rho.isna().values   # pairs without a ChIP TF-TF row (or below the cut): compute here
    for i_ in np.flatnonzero(_m):
        r_ = CTS_S1(X["T0"][:, [uix[U.x[i_]]]].astype(float), X["T0"][:, [uix[U.y[i_]]]].astype(float), CL["T0"], keys=["rho", "z_rho"])
        U.loc[i_, "s0_rho"], U.loc[i_, "s0_z_rho"] = float(np.ravel(r_["rho"])[0]), float(np.ravel(r_["z_rho"])[0])
    U.to_csv(f"{OUT}/all_pairs.csv.gz", index=False, compression="gzip")
    P(f"wrote {OUT}/all_pairs.csv.gz", U.shape, "| h > 0 both:", int(((U.h0_x > 0) & (U.h0_y > 0)).sum()), "| Stage I & h > 0:", int((U.pass_stage1_15h & (U.h0_x > 0) & (U.h0_y > 0)).sum()),
      "| Stage II (p < 0.05):", int((U.tw15_p_rho_Delta < 0.05).sum()))
