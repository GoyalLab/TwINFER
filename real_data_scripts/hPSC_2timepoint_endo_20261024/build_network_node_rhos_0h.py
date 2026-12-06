#!/usr/bin/env python3
"""[2026-12-03, user (all-pairs TwINFER network, fan-out counts): "and for how many of these does rho_s change over time"]  NOT FINAL.
rho_s at 0 h for every node pair of network_node_allpairs_20261203 (build_network_node_allpairs.py), same package call as its 15 h Stage II columns
(exact variance, twins only), so the shared part can be compared between 0 h and 15 h.
Change : d = tw15_rho_s - tw0_rho_s; SE at each time = |rho_s / z_rho_s| (the package z); 0 h and 15 h are different cells -> independent,
         z_change = d / sqrt(SE0^2 + SE15^2), two-sided p. Pairs with z_rho_s = 0 or NaN at a time -> NaN.
Check  : tw0_rho_s equals C_0h of all_pairs.csv.gz (package variance, twins only: rho_s does not depend on the variance setting).
Output : analysis_data/hpsc_cross_correlation/network_node_allpairs_20261203/rhos_0h_vs_15h.csv
Run    : python build_network_node_rhos_0h.py   (twinfer-code env; ~40 s, ~3 GB: loads the data via sections 1-3 of random_standins_L_grnboost2.py)
"""
import functools, inspect, os, sys
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX"): os.environ.pop(k_, None)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_czs.clone_twin_stats_matrix).parameters:   # as build_tf15_allgene_targets.py (sections 1-3 validation)
        _czs.clone_twin_stats_matrix = functools.partial(_czs.clone_twin_stats_matrix, variance="package", include_singletons=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics")
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, N, P ...
    from scipy.stats import norm
    CTS_EX = functools.partial(_ORIG, include_singletons=False); assert _czs.DEFAULT_VARIANCE == "exact"
    D = f"{N}/network_node_allpairs_20261203"
    U = pd.read_csv(f"{D}/all_pairs.csv.gz", usecols=["x", "y", "C_0h", "tw15_rho_s", "tw15_z_rho_s"])
    out = {}
    for x_, ix_ in U.groupby("x").indices.items():
        yy = uix[U.y.values[ix_]].values
        r_ = CTS_EX(X["T0"][:, [uix[x_]]].astype(float), X["T0"][:, yy].astype(float), CL["T0"], keys=["rho_s", "z_rho_s", "n_eff"])
        for k_, v_ in r_.items(): out.setdefault(f"tw0_{k_}", np.full(len(U), np.nan))[ix_] = np.asarray(v_).ravel()
    for k_, v_ in out.items(): U[k_] = v_
    assert np.allclose(U.tw0_rho_s, U.C_0h, atol=1e-10), "tw0_rho_s != C_0h"
    P("check tw0_rho_s = C_0h: ok", len(U))
    with np.errstate(divide="ignore", invalid="ignore"):
        se0, se15 = np.abs(U.tw0_rho_s / U.tw0_z_rho_s), np.abs(U.tw15_rho_s / U.tw15_z_rho_s)
        U["d_rho_s"] = U.tw15_rho_s - U.tw0_rho_s; U["z_change"] = U.d_rho_s / np.sqrt(se0 ** 2 + se15 ** 2)
    U.loc[~np.isfinite(U.z_change), "z_change"] = np.nan; U["p_change"] = 2 * norm.sf(U.z_change.abs())
    U.drop(columns="C_0h").to_csv(f"{D}/rhos_0h_vs_15h.csv", index=False)
    P("wrote rhos_0h_vs_15h.csv", U.shape, "| finite z_change", int(U.z_change.notna().sum()))
