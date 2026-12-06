#!/usr/bin/env python3
"""Direction rules on the TF -> TF ChIP pairs that the endo2 direction pipeline drops (its targets must be non-TFs). NOT FINAL.
Pairs : ChIP-Atlas any-cell-type list (yscher's), both genes Lambert TFs, detected >= 5 % at both times, heritable at 0 h (yscher's rule, h0 >= the run's cut-off 0.137,
        BH over 9,990 genes in direction_pipeline_endo2.py), Stage I at 15 h (|z_rho| >= 3.057, the cut-off of that run's BH). A pair bound both ways is ONE unordered pair
        (x = alphabetically first); columns chip_xy / chip_yx say which directions are bound. Stage II = |z_rho_Delta| > 1.96 at 15 h.
Clones, rho_dag, L, gamma (jackknife), z_dir (sandwich, package C at 15 h) exactly as direction_pipeline_endo2.py; BH for L (both directions) and gamma over these pairs,
        separately at Stage I and Stage I + II. No stand-in null (both genes are TFs).
usage: tf_tf_pairs_direction.py
Output: direction_pipeline/anycell_allstandins/tf_tf_direction_pairs.csv, tf_tf_direction_summary.csv
"""
import sys
import anndata as ad, h5py, numpy as np, pandas as pd
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import clone_twin_stats_matrix, benjamini_hochberg, weighted_ranks
YS = "/gpfs/projects/b1255/yscher/Transcriptomic Distance"; D = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline/anycell_allstandins"
H = f"{R}/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes_barcodes2runs.h5ad"; ZD, FDR = 1.96, .05
P0 = pd.read_csv(f"{D}/dropped_tf_tf_pairs.csv")                    # 91 directed ChIP pairs passing Stage I, both heritable
bound = set(zip(P0.x, P0.y)); U = sorted({tuple(sorted(p)) for p in bound})
P = pd.DataFrame(U, columns=["x", "y"]); P["chip_xy"] = [(a, b) in bound for a, b in U]; P["chip_yx"] = [(b, a) in bound for a, b in U]
G = sorted(set(P.x) | set(P.y)); print("unordered TF pairs", len(P), "| genes", len(G), flush=True)
ALIAS = {"C": "rho_s", "sigma_C": "sigma_rho_s"}


def stats(Xm, Ym, clone, keys, **kw):
    try: return clone_twin_stats_matrix(Xm, Ym, clone, keys=keys, **kw)
    except KeyError:
        out = clone_twin_stats_matrix(Xm, Ym, clone, keys=[ALIAS.get(k, k) for k in keys], **kw); return {k: out[ALIAS.get(k, k)] for k in keys}


with h5py.File(H, "r") as f:
    obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
    lab = pd.read_csv(f"{YS}/exports/twinfer_2way_endo/merged_sidereaction/singletcode_sweep/min4_dom50_diff0/clone_labels_union_umis.csv", keep_default_na=False).clone_by_singlet_category.to_numpy()
    tp = obs.timepoint.astype(str).to_numpy(); ROWS = {t: np.flatnonzero((tp == t) & (lab != "")) for t in ("T0", "T15")}; CL = {t: lab[ROWS[t]] for t in ROWS}
    gp = pd.Series(np.arange(len(genes)), index=genes); rem = -np.ones(len(genes), int); rem[gp[G].values] = np.arange(len(G)); X = {}
    for t, rr in ROWS.items():
        M_ = np.zeros((len(rr), len(G)))
        for k, r in enumerate(rr):
            a, b = ptr[r], ptr[r + 1]; J = f["X/indices"][a:b]; V = f["X/data"][a:b].astype(float); m = rem[J] >= 0; M_[k, rem[J[m]]] = V[m] / V.sum() * 1e4
        X[t] = M_
gi = pd.Series(np.arange(len(G)), index=G); xi, yi = gi[P.x].values, gi[P.y].values; sh = np.intersect1d(CL["T0"], CL["T15"]); M = len(sh)
S15 = stats(X["T15"], X["T15"], CL["T15"], ["rho", "z_rho", "z_rho_Delta"]); S0 = stats(X["T0"], X["T0"], CL["T0"], ["C", "h_x"])
SC = stats(X["T15"], X["T15"], CL["T15"], ["C", "sigma_C"], variance="sandwich")
P["rho_15h"], P["z_rho_15h"], P["z_rho_Delta_15h"] = S15["rho"][xi, yi], S15["z_rho"][xi, yi], S15["z_rho_Delta"][xi, yi]; P["stage2"] = P.z_rho_Delta_15h.abs() > ZD
P["C_0h"] = S0["C"][xi, yi]; h0 = np.diag(S0["h_x"]); P["h0_x"], P["h0_y"] = h0[xi], h0[yi]; P["C_15h"], P["sd_C_15h"] = SC["C"][xi, yi], SC["sigma_C"][xi, yi]
# rho_dag (yscher's recipe) with per-clone influence
Rk = {}
for t in ("T0", "T15"):
    w = 1 / pd.Series(CL[t]).map(pd.Series(CL[t]).value_counts()).values; Rk[t] = np.column_stack([weighted_ranks(X[t][:, q], w) for q in range(len(G))])
g0, g1 = pd.Series(np.arange(len(CL["T0"]))).groupby(CL["T0"]).indices, pd.Series(np.arange(len(CL["T15"]))).groupby(CL["T15"]).indices; a_, b_, w_, cc_ = [], [], [], []
for k, c in enumerate(sh):
    u, vv = np.meshgrid(g0[c], g1[c]); a_.append(u.ravel()); b_.append(vv.ravel()); w_.append(np.full(u.size, 1 / u.size)); cc_.append(np.full(u.size, k))
a_, b_, w_, cc_ = map(np.concatenate, (a_, b_, w_, cc_)); XA, XB = Rk["T0"][a_], Rk["T15"][b_]; Gc = np.zeros((M, len(w_))); Gc[cc_, np.arange(len(w_))] = 1


def rdag(p, q, w, influence=False):
    w = w / w.sum(); ca, cb = XA[:, p] - w @ XA[:, p], XB[:, q] - w @ XB[:, q]; xa, xb = ca / np.sqrt(w @ (ca * ca)), cb / np.sqrt(w @ (cb * cb)); r = (w[:, None] * xa * xb).sum(0)
    return (r, Gc @ ((w * M)[:, None] * (xa * xb - r * (xa ** 2 + xb ** 2) / 2))) if influence else r


selfc = rdag(np.arange(len(G)), np.arange(len(G)), w_); fw, ufw = rdag(xi, yi, w_, True); rv, urv = rdag(yi, xi, w_, True)
P["rho_dag_fw"], P["rho_dag_rv"], P["self_x"], P["self_y"] = fw, rv, selfc[xi], selfc[yi]
P["sd_dag_fw"], P["sd_dag_rv"] = np.sqrt(ufw.var(0, ddof=1) / M), np.sqrt(urv.var(0, ddof=1) / M)
P["L_fw"] = fw - P.C_0h / P.h0_y * P.self_y; P["L_rv"] = rv - P.C_0h / P.h0_x * P.self_x; sq = np.sqrt(M - 1)
P["z_L_fw"], P["z_L_rv"] = np.sign(P.rho_15h) * P.L_fw * sq, np.sign(P.rho_15h) * P.L_rv * sq
P["gamma"] = np.abs(fw) - np.abs(rv); jk = np.array([np.abs(rdag(xi, yi, np.where(cc_ == k, 0., w_))) - np.abs(rdag(yi, xi, np.where(cc_ == k, 0., w_))) for k in range(M)])
P["z_gamma"] = P.gamma / np.sqrt((M - 1) / M * ((jk - jk.mean(0)) ** 2).sum(0))
for d_, r_ in (("fw", fw), ("rv", rv)): P[f"z_dir_{d_}"] = (np.abs(r_) - np.abs(P.C_15h)) / np.sqrt(P[f"sd_dag_{d_}"] ** 2 + P.sd_C_15h ** 2)
lab_ = lambda a, b, both=True: np.select([a & ~b, b & ~a] + ([a & b] if both else []), ["x leads", "y leads"] + (["both"] if both else []), "none")
summ = []
for lv, keep in (("Stage I", np.ones(len(P), bool)), ("Stage I + II", P.stage2.values)):
    tag = "stage1" if lv == "Stage I" else "stage12"; m = keep; n = int(m.sum()); zf, zr = P.z_L_fw.values[m], P.z_L_rv.values[m]
    q = benjamini_hochberg(2 * norm.sf(np.abs(np.r_[zf, zr]))); P.loc[m, f"call_L_{tag}"] = lab_((q[:n] <= FDR) & (zf > 0), (q[n:] <= FDR) & (zr > 0))
    qg = benjamini_hochberg(2 * norm.sf(np.abs(P.z_gamma.values[m]))); gm = P.gamma.values[m]; P.loc[m, f"call_gamma_{tag}"] = lab_((qg <= FDR) & (gm > 0), (qg <= FDR) & (gm < 0), False)
    P.loc[m, f"call_zdir_{tag}"] = lab_(P.z_dir_fw.values[m] > ZD, P.z_dir_rv.values[m] > ZD)
    summ.append(dict(level=lv, pairs=n, **{f"{r}_{c.replace(' ', '_')}": int((P.loc[m, f"call_{r}_{tag}"] == c).sum()) for r in ("L", "gamma", "zdir") for c in ("x leads", "y leads", "both")}))
P.to_csv(f"{D}/tf_tf_direction_pairs.csv", index=False); S = pd.DataFrame(summ); S.to_csv(f"{D}/tf_tf_direction_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(S.to_string(index=False))
c = [k for k in P.columns if k.startswith("call_")]; Q = P[(P[c] != "none").any(axis=1) & P[c].notna().any(axis=1)]
print(Q[["x", "y", "chip_xy", "chip_yx", "rho_15h", "stage2", "rho_dag_fw", "rho_dag_rv", "z_L_fw", "z_L_rv", "z_gamma", "z_dir_fw", "z_dir_rv"] + c].round(2).to_string(index=False))
