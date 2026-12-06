#!/usr/bin/env python3
"""[2026-12-03, user (top-10 TF networks): "how does z_rho_Delta increase between t0 and t1 overall - full distribution"]  NOT FINAL.
Pairs : every ChIP TF-TF pair of the one-way (tftf_oneway_anycell_20261126) + two-way (tftf_twoway_anycell_20261203) files (~98k), the set ranked for the
        TF networks; NO Stage I restriction.
Stats : at 0 h and at 15 h separately: z_rho_Delta / rho_Delta / n_eff / rho_s / z_rho_s = package twins only, exact variance (as tw15_* everywhere), from
        the package's _pair_matrices on cells of clones with >= 2 cells at that time (= clone_twin_stats_matrix include_singletons=False, without the
        n_eff < 20 shuffle p, which z does not use); rho / z_rho with singletons, package variance (Stage I at that time: |z_rho| >= z* = 3.0522).
Check : tw15 z_rho_Delta / rho_s / n_eff = the one-way / two-way files' tw15 columns where present (Stage I pairs).
Output: analysis_data/hpsc_cross_correlation/tftf_zrhoDelta_0h_15h_20261203[_test]/pairs.csv.gz
Env   : TEST=1 (first 5 TFs as x)
Run   : SLURM (loads the data via sections 1-3 of random_standins_L_grnboost2.py, ~3 GB)
"""
import functools, inspect, os, sys
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    TEST_ = os.environ.get("TEST") == "1"
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX"): os.environ.pop(k_, None)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_czs.clone_twin_stats_matrix).parameters:   # as build_tf15_allgene_targets.py (sections 1-3 validation)
        _czs.clone_twin_stats_matrix = functools.partial(_czs.clone_twin_stats_matrix, variance="package", include_singletons=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics")
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, N, P ...
    from twinfer.inference.covariance_decomposition_z_scores import CloneStructure, _gene_block, _pair_matrices
    CTS_S1 = functools.partial(_ORIG, variance="package", include_singletons=True)
    OUT = f"{N}/tftf_zrhoDelta_0h_15h_20261203{'_test' if TEST_ else ''}"; os.makedirs(OUT, exist_ok=True); ZSTAR = 3.0522
    cols = ["x", "y", "tw15_z_rho_Delta", "tw15_rho_s", "tw15_n_eff"]
    W = pd.concat([pd.read_csv(f"{N}/tftf_oneway_anycell_20261126/all_pairs.csv.gz", usecols=lambda c: c in cols).assign(chip_set="one-way"),
                   pd.read_csv(f"{N}/tftf_twoway_anycell_20261203/all_pairs.csv.gz", usecols=lambda c: c in cols).assign(chip_set="two-way")], ignore_index=True)
    assert not W.duplicated(["x", "y"]).any()
    W = W.rename(columns={c: c + "_file" for c in cols[2:] if c in W})
    if TEST_: W = W[W.x.isin(sorted(W.x.unique())[:5])].reset_index(drop=True)
    P("pairs", len(W), "| x TFs", W.x.nunique(), "| genes", len(set(W.x) | set(W.y)))
    G = np.array(sorted(set(W.x) | set(W.y))); gi = pd.Series(np.arange(len(G)), index=G); xi, yi = gi[W.x].values, gi[W.y].values
    for t, lab in (("T0", "0h"), ("T15", "15h")):
        Xt = X[t][:, uix[G].values].astype(float)
        vc = pd.Series(CL[t]).value_counts(); tw = pd.Series(CL[t]).map(vc).values >= 2
        s = CloneStructure(CL[t][tw]); Xtw = Xt[tw]
        res = {k: np.full(len(W), np.nan) for k in ("z_rho_Delta", "rho_Delta", "n_eff", "rho_s", "z_rho_s")}
        by = _gene_block(s, Xtw)
        ux = np.unique(xi)
        for a in range(0, len(ux), 25):                                   # x chunks of 25 genes x all genes
            xs = ux[a:a + 25]; bx = _gene_block(s, Xtw[:, xs]); Mm = _pair_matrices(s, bx, by, "exact")
            pos = pd.Series(np.arange(len(xs)), index=xs); sel = np.flatnonzero(np.isin(xi, xs))
            for k in res: res[k][sel] = Mm[k][pos[xi[sel]].values, yi[sel]]
        for k, v in res.items(): W[f"tw{lab}_{k}"] = v
        r1 = {"rho": np.full(len(W), np.nan), "z_rho": np.full(len(W), np.nan)}   # Stage I statistics at this time (with singletons, package variance)
        for x_, ix_ in W.groupby("x").indices.items():
            r_ = CTS_S1(Xt[:, [gi[x_]]], Xt[:, yi[ix_]], CL[t], keys=["rho", "z_rho"])
            for k in r1: r1[k][ix_] = np.asarray(r_[k]).ravel()
        W[f"s{lab}_rho"], W[f"s{lab}_z_rho"] = r1["rho"], r1["z_rho"]; W[f"stage1_{lab}"] = W[f"s{lab}_z_rho"].abs() >= ZSTAR - 1e-9
        P(t, "done | Stage I", int(W[f"stage1_{lab}"].sum()))
    m = W.tw15_z_rho_Delta_file.notna()
    for a_, b_ in (("tw15h_z_rho_Delta", "tw15_z_rho_Delta_file"), ("tw15h_rho_s", "tw15_rho_s_file"), ("tw15h_n_eff", "tw15_n_eff_file")):
        if b_ in W: assert np.allclose(W.loc[m, a_], W.loc[m, b_], atol=1e-8, equal_nan=True), (a_, float(np.nanmax(np.abs(W.loc[m, a_] - W.loc[m, b_]))))
    P("check 15 h z_rho_Delta / rho_s / n_eff = files:", int(m.sum()), "pairs equal")
    W.to_csv(f"{OUT}/pairs.csv.gz", index=False)
    d = W.tw15h_z_rho_Delta - W.tw0h_z_rho_Delta
    P("wrote", W.shape, "| median z_rho_Delta 0 h", round(float(W.tw0h_z_rho_Delta.median()), 3), "15 h", round(float(W.tw15h_z_rho_Delta.median()), 3),
      "| median |z| 0 h", round(float(W.tw0h_z_rho_Delta.abs().median()), 3), "15 h", round(float(W.tw15h_z_rho_Delta.abs().median()), 3), "| median change", round(float(d.median()), 3))
