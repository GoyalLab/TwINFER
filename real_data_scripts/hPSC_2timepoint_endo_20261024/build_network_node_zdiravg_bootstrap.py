#!/usr/bin/env python3
"""[2026-12-03, AVG VARIANT of build_network_node_zdir0_bootstrap.py, user: "and what if instead of r_s(0) - you take average of rho_s(0), rho_s(15)"]
 Davg(x->y) = |rho_dag(x->y)| - (|rho_s,0h| + |rho_s,15h|) / 2 (abs of each term, as z_dir); the bootstrap resamples the union of the cross clones, the
 0 h twin clones and the 15 h twin clones (a clone in several groups is drawn once and counts in each). rho_s,15h checked = all_pairs tw15_rho_s
 (Stage I pairs; package twins only). Output zdiravg_bootstrap.csv (z_avg_dir_*). Original docstring follows.
[2026-12-03, user (all-pairs TwINFER network, after the rho_s 0 h vs 15 h change): "can you then calculate z-scores for rho_dagger - rho_s (t=0)
 - and its z-score"]  NOT FINAL.  Copy of the method of endo2_zdir_v2_bootstrap.py (2026-11-22, the clone-level bootstrap = reference SD for z_dir) with
 rho_s at 0 h instead of 15 h, on the node pairs of network_node_allpairs_20261203.
D0(x->y) = |rho_dag(x->y)| - |rho_s,0h(x,y)|  (rho_dag = cross-time clone correlation x at 0 h -> y at 15 h over the M cross clones; rho_s,0h = package
          twin rho_s at 0 h, twins only); same for y->x. Absolute values as z_dir.
SD      : clone-level BOOTSTRAP: the union of the cross clones and the 0 h twin clones is resampled with replacement (a clone in both is drawn once and
          counts in both terms -> their covariance is kept), B draws, ranks fixed; per draw rho_dag (z form of the pipeline) and rho_s,0h (package twin
          form) recomputed.  sd = SD of D0*, bias = mean D0* - D0, z0_dir = (D0 - bias) / sd, two-sided p; also z0_dir_raw = D0 / sd.
Checks  : rho_dag = all_pairs rho_dag_fw / rv; rho_s,0h = all_pairs C_0h (= tw0_rho_s).
Data    : as endo2_zdir_v2_bootstrap.py (h5ad endo2 2 runs, yscher's min4_dom50_diff0 clone labels READ ONLY, CP10k -> weighted ranks).
Output  : analysis_data/hpsc_cross_correlation/network_node_allpairs_20261203/zdir0_bootstrap.csv
Env     : B (default 2000)
Run     : python build_network_node_zdir0_bootstrap.py   (twinfer-code env; < 2 min, < 2 GB)
"""
import os, sys, time
import numpy as np, pandas as pd, h5py, anndata as ad
from scipy import sparse
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import weighted_ranks, CloneStructure, _gene_block
H = f"{R}/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes_barcodes2runs.h5ad"
YS = "/gpfs/projects/b1255/yscher/Transcriptomic Distance"      # read only
D_ = f"{R}/analysis_data/hpsc_cross_correlation/network_node_allpairs_20261203"
B = int(os.environ.get("B", "2000"))
t0 = time.time(); P = lambda *a: print(f"[{time.time() - t0:.0f}s]", *a, flush=True)

t = pd.read_csv(f"{D_}/all_pairs.csv.gz", usecols=["x", "y", "rho_dag_fw", "rho_dag_rv", "C_0h", "tw15_rho_s"])
need = np.array(sorted(set(t.x) | set(t.y)))
with h5py.File(H, "r") as f:
    obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
    CLy = pd.read_csv(f"{YS}/exports/twinfer_2way_endo/merged_sidereaction/singletcode_sweep/min4_dom50_diff0/clone_labels_union_umis.csv", keep_default_na=False)
    assert (CLy.cell.values == obs.index.astype(str).values).all()
    lab, tp = CLy.clone_by_singlet_category.to_numpy(), obs.timepoint.astype(str).to_numpy()
    ROWS = {tt: np.flatnonzero((tp == tt) & (lab != "")) for tt in ("T0", "T15")}
    gpos = pd.Series(np.arange(len(genes)), index=genes); col = -np.ones(len(genes), int); col[gpos[need].values] = np.arange(len(need)); X = {}
    for tt, rr in ROWS.items():
        V = np.zeros((len(rr), len(need)))
        for k, r in enumerate(rr):
            a, b = ptr[r], ptr[r + 1]; J = f["X/indices"][a:b]; Dv = f["X/data"][a:b].astype(float); m_ = col[J] >= 0; V[k, col[J[m_]]] = Dv[m_] / Dv.sum() * 1e4
        X[tt] = V
P("cells", {k: len(v) for k, v in ROWS.items()}, "genes", len(need))
CL = {tt: lab[rr] for tt, rr in ROWS.items()}; gi = pd.Series(np.arange(len(need)), index=need)
sh = np.intersect1d(CL["T0"], CL["T15"]); M = len(sh)
cm, cq = {}, {}                                                     # cross terms per cross clone (as endo2_zdir_v2_bootstrap.py)
for tt in ("T0", "T15"):
    w = 1 / pd.Series(CL[tt]).map(pd.Series(CL[tt]).value_counts()).values
    Rk = np.column_stack([weighted_ranks(X[tt][:, q], w) for q in range(len(need))]); g = pd.Series(np.arange(len(CL[tt]))).groupby(CL[tt]).indices
    cm[tt] = np.stack([Rk[g[c]].mean(0) for c in sh]); cq[tt] = np.stack([(Rk[g[c]] ** 2).mean(0) for c in sh])
# 0 h twin structure (package)   [CHANGED vs endo2_zdir_v2_bootstrap.py: T15 -> T0]
# s0 = CloneStructure(CL["T0"]); blk = _gene_block(s0, X["T0"]); ra, rb, wp = blk["ra"], blk["rb"], s0.wp   # [replaced: ranked over all labelled cells]
# package twins-only rho_s (include_singletons=False, = C_0h): only cells of clones with >= 2 cells at 0 h, ranked among themselves
_vc = pd.Series(CL["T0"]).value_counts(); tw0 = pd.Series(CL["T0"]).map(_vc).values >= 2
s0 = CloneStructure(CL["T0"][tw0]); blk = _gene_block(s0, X["T0"][tw0]); ra, rb, wp = blk["ra"], blk["rb"], s0.wp
twin_labels = np.unique(CL["T0"][tw0]); Nt = len(twin_labels)
Gp = sparse.csr_matrix((np.ones(len(wp)), (s0.twin_clone_of_pair, np.arange(len(wp)))), shape=(Nt, len(wp)))
Mc = np.asarray(Gp @ (wp[:, None] * 0.5 * (ra ** 2 + rb ** 2)))
# [avg variant] 15 h twin structure, twins only (as 0 h)
_vc15 = pd.Series(CL["T15"]).value_counts(); tw15 = pd.Series(CL["T15"]).map(_vc15).values >= 2
s15 = CloneStructure(CL["T15"][tw15]); blk15 = _gene_block(s15, X["T15"][tw15]); ra15, rb15, wp15 = blk15["ra"], blk15["rb"], s15.wp
twin15 = np.unique(CL["T15"][tw15]); Nt15 = len(twin15)
Gp15 = sparse.csr_matrix((np.ones(len(wp15)), (s15.twin_clone_of_pair, np.arange(len(wp15)))), shape=(Nt15, len(wp15)))
Mc15 = np.asarray(Gp15 @ (wp15[:, None] * 0.5 * (ra15 ** 2 + rb15 ** 2)))
# U = np.union1d(sh, twin_labels); u_cross = pd.Series(np.arange(len(U)), U)[sh].to_numpy(); u_twin = pd.Series(np.arange(len(U)), U)[twin_labels].to_numpy()
U = np.union1d(np.union1d(sh, twin_labels), twin15); _ui = pd.Series(np.arange(len(U)), U)
u_cross, u_twin, u_twin15 = _ui[sh].to_numpy(), _ui[twin_labels].to_numpy(), _ui[twin15].to_numpy()
P(f"15 h twin clones {Nt15}; shared with cross {len(np.intersect1d(sh, twin15))}; union of all {len(U)}")
P(f"cross clones {M}, 0 h twin clones {Nt}, shared {len(np.intersect1d(sh, twin_labels))}, union {len(U)}; B = {B}")
rng = np.random.default_rng(20261203); Wu = np.stack([np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(B)]).astype(float)
Wc, Wt, Wt15 = Wu[:, u_cross], Wu[:, u_twin], Wu[:, u_twin15]

xi, yi = gi[t.x].to_numpy(), gi[t.y].to_numpy()
cxy = np.asarray(Gp @ (wp[:, None] * 0.5 * (ra[:, xi] * rb[:, yi] + rb[:, xi] * ra[:, yi])))
C_obs = cxy.sum(0) / np.sqrt(Mc[:, xi].sum(0) * Mc[:, yi].sum(0))
assert np.allclose(C_obs, t.C_0h, atol=1e-8), f"rho_s 0 h differs from C_0h: max {np.abs(C_obs - t.C_0h).max()}"
Cb = (Wt @ cxy) / np.sqrt((Wt @ Mc[:, xi]) * (Wt @ Mc[:, yi]))
cxy15 = np.asarray(Gp15 @ (wp15[:, None] * 0.5 * (ra15[:, xi] * rb15[:, yi] + rb15[:, xi] * ra15[:, yi])))
C15 = cxy15.sum(0) / np.sqrt(Mc15[:, xi].sum(0) * Mc15[:, yi].sum(0)); ok15 = t.tw15_rho_s.notna().values
assert np.allclose(C15[ok15], t.tw15_rho_s[ok15], atol=1e-8), f"rho_s 15 h differs: max {np.abs(C15[ok15] - t.tw15_rho_s[ok15]).max()}"
C15b = (Wt15 @ cxy15) / np.sqrt((Wt15 @ Mc15[:, xi]) * (Wt15 @ Mc15[:, yi]))
Cavg, Cavgb = (np.abs(C_obs) + np.abs(C15)) / 2, (np.abs(Cb) + np.abs(C15b)) / 2
out = t[["x", "y"]].copy(); out["rho_s_0h"], out["rho_s_15h"], out["abs_rho_s_avg"] = C_obs, C15, Cavg
for d, (src, dst) in (("fw", (xi, yi)), ("rv", (yi, xi))):
    def rdag(Wm):
        sw = Wm.sum(1, keepdims=True); m0 = (Wm @ cm["T0"][:, src]) / sw; m1 = (Wm @ cm["T15"][:, dst]) / sw
        s0_ = np.sqrt((Wm @ cq["T0"][:, src]) / sw - m0 ** 2); s1_ = np.sqrt((Wm @ cq["T15"][:, dst]) / sw - m1 ** 2)
        return ((Wm @ (cm["T0"][:, src] * cm["T15"][:, dst])) / sw - m0 * m1) / (s0_ * s1_)
    rd = rdag(np.ones((1, M)))[0]; assert np.allclose(rd, t[f"rho_dag_{d}"], atol=1e-6), f"rho_dag {d} differs: max {np.abs(rd - t[f'rho_dag_{d}']).max()}"
    # Rb = rdag(Wc); Dobs = np.abs(rd) - np.abs(C_obs); Db = np.abs(Rb) - np.abs(Cb)   # [avg variant]
    Rb = rdag(Wc); Dobs = np.abs(rd) - Cavg; Db = np.abs(Rb) - Cavgb
    sd = Db.std(0, ddof=1); bias = Db.mean(0) - Dobs
    out[f"rho_dag_{d}"], out[f"Davg_{d}"], out[f"sd_boot_{d}"], out[f"bias_boot_{d}"] = rd, Dobs, sd, bias
    out[f"zavg_dir_raw_{d}"] = Dobs / sd; out[f"zavg_dir_{d}"] = (Dobs - bias) / sd; out[f"pavg_dir_{d}"] = 2 * norm.sf(np.abs(out[f"zavg_dir_{d}"]))
P("checks rho_dag / rho_s 0 h / rho_s 15 h: ok")
out.to_csv(f"{D_}/zdiravg_bootstrap.csv", index=False)
P("wrote zdiravg_bootstrap.csv", out.shape)
