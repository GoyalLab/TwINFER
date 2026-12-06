#!/usr/bin/env python3
"""endo2_zdir_v2_bootstrap.py  (2026-11-22, user: "implement the corrected z_dir ... check it against a clone-level bootstrap on endo2 ... test it
locally"). NOT FINAL.

z_dir(x->y) = D / SD, D = |rho_dag(x->y)| - |rho_s,15h(x,y)| on the Stage I pairs of the h-filtered _v2 runs (relevant, anycell, nochip; TF and stand-ins).
Versions:
  z_dir      pipeline (sandwich SDs, no covariance)                       = tested_pairs z_dir_fw / z_dir_rv
  z_dir_cov  pipeline + covariance of the shared clones (sandwich)         = z_dir_*_cov
  z_dir_v2   exact re-pairing SD of rho_dag (exact_sd_rho_dag_*), PACKAGE SD of rho_s at 15 h, the covariance of z_dir_cov, and the
             folded-normal correction of both absolute values: for an estimate a with SD s,
               E|A| = s sqrt(2/pi) exp(-a^2 / 2s^2) + a (1 - 2 Phi(-a/s)),   Var|A| = a^2 + s^2 - E|A|^2
             bias = (E|A_dag| - |a_dag|) - (E|A_s| - |a_s|);  SD^2 = Var|A_dag| + Var|A_s| - 2 sign(a_dag) sign(a_s) cov;  z = (D - bias) / SD
Reference: clone-level BOOTSTRAP. The union of the cross clones (0 h and 15 h) and the 15 h twin clones is resampled with replacement
(a clone that is both is drawn once and counts in both terms), B draws, ranks fixed; per draw rho_dag (the pipeline's z form: clone means
standardised by the cell-level SD over the cross clones) and rho_s (package twin form, twin ranks centred as in _gene_block) are recomputed.
  sd_boot = SD of D*;  bias_boot = mean D* - D;  z_boot = (D - bias_boot) / sd_boot
Checks: rho_dag vs tested_pairs, rho_s vs C_15h, package sigma_rho_s via clone_twin_stats_matrix.
Outputs: analysis_data/hpsc_cross_correlation/exact_null_checks_20261121/zdir_v2_bootstrap_{pairs_<list>.csv.gz, summary.txt}
Env: B (default 1000), LISTS (default relevant,anycell,nochip)
"""
import os, sys, time
import numpy as np, pandas as pd, h5py, anndata as ad
from scipy import sparse
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import weighted_ranks, CloneStructure, _gene_block, _pair_matrices
H = f"{R}/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes_barcodes2runs.h5ad"
YS = "/gpfs/projects/b1255/yscher/Transcriptomic Distance"      # read only
BASE = f"{R}/analysis_data/hpsc_cross_correlation"; OUT = f"{BASE}/exact_null_checks_20261121"
B = int(os.environ.get("B", "1000")); LISTS = os.environ.get("LISTS", "relevant,anycell,nochip").split(",")
t0 = time.time(); P = lambda *a: print(f"[{time.time() - t0:.0f}s]", *a, flush=True)

T = {L: pd.read_csv(f"{BASE}/{L}_allstandins_repairing_v2/tested_pairs.csv.gz") for L in LISTS}
need = np.array(sorted(set().union(*[set(t.x) | set(t.y) for t in T.values()])))
with h5py.File(H, "r") as f:
    obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
    CLy = pd.read_csv(f"{YS}/exports/twinfer_2way_endo/merged_sidereaction/singletcode_sweep/min4_dom50_diff0/clone_labels_union_umis.csv", keep_default_na=False)
    assert (CLy.cell.values == obs.index.astype(str).values).all()
    lab, tp = CLy.clone_by_singlet_category.to_numpy(), obs.timepoint.astype(str).to_numpy()
    ROWS = {t: np.flatnonzero((tp == t) & (lab != "")) for t in ("T0", "T15")}
    gpos = pd.Series(np.arange(len(genes)), index=genes); col = -np.ones(len(genes), int); col[gpos[need].values] = np.arange(len(need)); X = {}
    for t, rr in ROWS.items():
        V = np.zeros((len(rr), len(need)))
        for k, r in enumerate(rr):
            a, b = ptr[r], ptr[r + 1]; J = f["X/indices"][a:b]; Dv = f["X/data"][a:b].astype(float); m_ = col[J] >= 0; V[k, col[J[m_]]] = Dv[m_] / Dv.sum() * 1e4
        X[t] = V
CL = {t: lab[rr] for t, rr in ROWS.items()}; gi = pd.Series(np.arange(len(need)), index=need)
sh = np.intersect1d(CL["T0"], CL["T15"]); M = len(sh)
# cross terms per cross clone: clone mean and clone mean of squares of the ranks (pipeline: ranks within time over all labelled cells, weight 1/n_c)
cm, cq = {}, {}
for t in ("T0", "T15"):
    w = 1 / pd.Series(CL[t]).map(pd.Series(CL[t]).value_counts()).values
    Rk = np.column_stack([weighted_ranks(X[t][:, q], w) for q in range(len(need))]); g = pd.Series(np.arange(len(CL[t]))).groupby(CL[t]).indices
    cm[t] = np.stack([Rk[g[c]].mean(0) for c in sh]); cq[t] = np.stack([(Rk[g[c]] ** 2).mean(0) for c in sh])
# 15 h twin structure (package)
s15 = CloneStructure(CL["T15"]); blk = _gene_block(s15, X["T15"]); ra, rb, wp = blk["ra"], blk["rb"], s15.wp
twin_labels = np.unique(CL["T15"])[np.bincount(np.unique(CL["T15"], return_inverse=True)[1]) >= 2]; Nt = len(twin_labels)
Gp = sparse.csr_matrix((np.ones(len(wp)), (s15.twin_clone_of_pair, np.arange(len(wp)))), shape=(Nt, len(wp)))
Mc = np.asarray(Gp @ (wp[:, None] * 0.5 * (ra ** 2 + rb ** 2)))                       # per twin clone, per gene
# union of clones for the bootstrap
U = np.union1d(sh, twin_labels); u_cross = pd.Series(np.arange(len(U)), U)[sh].to_numpy(); u_twin = pd.Series(np.arange(len(U)), U)[twin_labels].to_numpy()
P(f"cross clones {M}, 15 h twin clones {Nt}, shared {len(np.intersect1d(sh, twin_labels))}, union {len(U)}")
rng = np.random.default_rng(20261122); Wu = np.stack([np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(B)]).astype(float)
Wc, Wt = Wu[:, u_cross], Wu[:, u_twin]


def fold(a, s):
    a, s = np.asarray(a, float), np.asarray(s, float); m1 = s * np.sqrt(2 / np.pi) * np.exp(-a ** 2 / (2 * s ** 2)) + a * (1 - 2 * norm.cdf(-a / s))
    return m1, np.maximum(a ** 2 + s ** 2 - m1 ** 2, 0)


lines = [f"cross clones {M}, 15 h twin clones {Nt}, shared {len(np.intersect1d(sh, twin_labels))}; B = {B}"]
for L, t in T.items():
    xi, yi = gi[t.x].to_numpy(), gi[t.y].to_numpy(); n = len(t)
    # observed rho_s and package SD at 15 h for these pairs (blocks of unique x)
    ux = np.unique(xi); px = pd.Series(np.arange(len(ux)), ux)[xi].to_numpy(); uy = np.unique(yi); py = pd.Series(np.arange(len(uy)), uy)[yi].to_numpy()
    by = _gene_block(s15, X["T15"][:, uy]); C_obs, sdC_pkg = np.empty(n), np.empty(n)
    for a0 in range(0, len(ux), 50):
        sel = np.flatnonzero((px >= a0) & (px < a0 + 50)); bx = _gene_block(s15, X["T15"][:, ux[a0:a0 + 50]]); Mm = _pair_matrices(s15, bx, by, variance="package")
        C_obs[sel], sdC_pkg[sel] = Mm["rho_s"][px[sel] - a0, py[sel]], Mm["sigma_rho_s"][px[sel] - a0, py[sel]]
    assert np.allclose(C_obs, t.C_15h, atol=1e-8), "rho_s differs from C_15h"
    # per twin clone cross-sister products for each pair
    cxy = np.asarray(Gp @ (wp[:, None] * 0.5 * (ra[:, xi] * rb[:, yi] + rb[:, xi] * ra[:, yi])))      # Nt x n
    Cb = (Wt @ cxy) / np.sqrt((Wt @ Mc[:, xi]) * (Wt @ Mc[:, yi]))                                    # B x n
    assert np.allclose(cxy.sum(0) / np.sqrt(Mc[:, xi].sum(0) * Mc[:, yi].sum(0)), C_obs, atol=1e-8)
    out = t[["set", "x", "y", "z_dir_fw", "z_dir_rv", "z_dir_fw_cov", "z_dir_rv_cov", "call_zdir_stage1"]].copy()
    for d, (src, dst) in (("fw", (xi, yi)), ("rv", (yi, xi))):
        def rdag(Wm):
            sw = Wm.sum(1, keepdims=True); m0 = (Wm @ cm["T0"][:, src]) / sw; m1 = (Wm @ cm["T15"][:, dst]) / sw
            s0 = np.sqrt((Wm @ cq["T0"][:, src]) / sw - m0 ** 2); s1 = np.sqrt((Wm @ cq["T15"][:, dst]) / sw - m1 ** 2)
            return ((Wm @ (cm["T0"][:, src] * cm["T15"][:, dst])) / sw - m0 * m1) / (s0 * s1)
        rd = rdag(np.ones((1, M)))[0]; assert np.allclose(rd, t[f"rho_dag_{d}"], atol=1e-6), f"{L} {d} rho_dag differs"
        Rb = rdag(Wc); Dobs = np.abs(rd) - np.abs(C_obs); Db = np.abs(Rb) - np.abs(Cb)
        sd_boot = Db.std(0, ddof=1); bias_boot = Db.mean(0) - Dobs
        # v2
        sdd, sdc = t[f"exact_sd_rho_dag_{d}"].to_numpy(), sdC_pkg
        var_cov = (Dobs / t[f"z_dir_{d}_cov"]) ** 2; s = np.sign(rd) * np.sign(C_obs); cov = s * (t[f"sd_dag_{d}"] ** 2 + t.sd_C_15h ** 2 - var_cov) / 2
        cov = np.where(np.isfinite(cov), cov, 0.0)
        e1, v1 = fold(rd, sdd); e2, v2 = fold(C_obs, sdc); bias_v2 = (e1 - np.abs(rd)) - (e2 - np.abs(C_obs))
        sd_v2 = np.sqrt(v1 + v2 - 2 * s * cov)
        out[f"D_{d}"], out[f"sd_boot_{d}"], out[f"bias_boot_{d}"], out[f"sd_v2_{d}"], out[f"bias_v2_{d}"] = Dobs, sd_boot, bias_boot, sd_v2, bias_v2
        out[f"sd_pipeline_{d}"] = np.sqrt(t[f"sd_dag_{d}"] ** 2 + t.sd_C_15h ** 2)
        out[f"z_boot_{d}"] = (Dobs - bias_boot) / sd_boot; out[f"z_v2_{d}"] = (Dobs - bias_v2) / sd_v2
    out.to_csv(f"{OUT}/zdir_v2_bootstrap_pairs_{L}.csv.gz", index=False)
    r = lambda a, b: np.corrcoef(np.r_[out[a + "_fw"], out[a + "_rv"]], np.r_[out[b + "_fw"], out[b + "_rv"]])[0, 1]
    med = lambda a: np.median(np.r_[out[a + "_fw"], out[a + "_rv"]])
    sdr = lambda a: np.r_[out[f"sd_{a}_fw"] / out.sd_boot_fw, out[f"sd_{a}_rv"] / out.sd_boot_rv]
    lines.append(f"=== {L}: {n:,} pairs")
    lines.append(f"  SD / bootstrap SD: pipeline median {np.median(sdr('pipeline')):.3f} (5-95 % {np.quantile(sdr('pipeline'), .05):.3f}-{np.quantile(sdr('pipeline'), .95):.3f}); "
                 f"v2 median {np.median(sdr('v2')):.3f} (5-95 % {np.quantile(sdr('v2'), .05):.3f}-{np.quantile(sdr('v2'), .95):.3f})")
    lines.append(f"  bias in units of bootstrap SD: bootstrap median {np.median(np.r_[out.bias_boot_fw / out.sd_boot_fw, out.bias_boot_rv / out.sd_boot_rv]):.3f}, "
                 f"v2 median {np.median(np.r_[out.bias_v2_fw / out.sd_boot_fw, out.bias_v2_rv / out.sd_boot_rv]):.3f}; corr(bias_v2, bias_boot) "
                 f"{np.corrcoef(np.r_[out.bias_v2_fw, out.bias_v2_rv], np.r_[out.bias_boot_fw, out.bias_boot_rv])[0, 1]:.3f}")
    lines.append(f"  corr with z_boot: z_dir {r('z_dir', 'z_boot'):.3f}, z_dir_cov {r('z_dir', 'z_boot') if False else np.corrcoef(np.r_[out.z_dir_fw_cov, out.z_dir_rv_cov], np.r_[out.z_boot_fw, out.z_boot_rv])[0, 1]:.3f}, z_v2 {r('z_v2', 'z_boot'):.3f}; "
                 f"median |z - z_boot|: z_dir {np.median(np.abs(np.r_[out.z_dir_fw - out.z_boot_fw, out.z_dir_rv - out.z_boot_rv])):.3f}, z_v2 {np.median(np.abs(np.r_[out.z_v2_fw - out.z_boot_fw, out.z_v2_rv - out.z_boot_rv])):.3f}")
    for st, g in out.groupby("set"):
        cnt = {}
        for name, a, b in (("z_dir", "z_dir_fw", "z_dir_rv"), ("z_dir_cov", "z_dir_fw_cov", "z_dir_rv_cov"), ("z_v2", "z_v2_fw", "z_v2_rv"), ("z_boot", "z_boot_fw", "z_boot_rv")):
            f_, r_ = g[a] > 1.96, g[b] > 1.96; cnt[name] = f"{int((f_ & ~r_).sum())}/{int((r_ & ~f_).sum())}"
        lines.append(f"  {st:30s} TF leads / target leads: " + "  ".join(f"{k} {v}" for k, v in cnt.items()))
    P(f"{L} done")
open(f"{OUT}/zdir_v2_bootstrap_summary.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
