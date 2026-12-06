#!/usr/bin/env python3
"""Clone-level robustness of the 22 TwINFER direction calls (no h filter, BH q <= 0.1: 21 TF -> target + 1 target -> TF). NOT FINAL.
[2026-12-03, user: "Leave-one-clone-out (or leave out the top 1-5 contributors) and recompute rho_dag, L and the normal p ... let's test this and 2"
 (2 = bootstrap the statistic, not the test)]
Calls   : pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz, Stage I, q_h0 <= 0.5 both (43,733 pairs), BH over both directions, q <= 0.1; p* = 2.273e-05.
          Each call in its called direction: reg -> tgt (fw: x -> y; the one rv call: y -> x).
Stats   : as the PDF rule (matched_null_pdf_rule_per_tf.py), over the M = 315 cross clones: rho_dag = mean_c z_reg(c) z'_tgt(c); L = mean_c e(c) z'_tgt(c),
          e = z_reg - k z_tgt, k = C_0h / h0_tgt (from the run; k and sigma_k held FIXED here); normal p: rho_dag SD = sqrt(Vp(z_reg) Vp(z'_tgt) / (m - 1)) (exact
          re-pairing SD), L SD^2 = Vp(e) Vp(z'_tgt) / (m - 1) + self_tgt^2 sigma_k^2 (self_tgt = mean z_tgt z'_tgt); p_dir_normal = max(p_rho, p_L) (1 if signs differ).
          z / z' are the pipeline's clone z (standardised once on all cells; not re-standardised after dropping clones). Vp = population variance over the clones used.
          The re-pairing p is NOT redone (the call's p_dir = max(re-pairing, normal); here only the normal parts) -> check: full-data normal p vs the run's.
Test 1  : leave-one-clone-out (315 x 22): rho_dag, L, p_dir_normal without each clone; and top-k removal: clones ranked by their contribution to rho_dag in the
          call's sign (z_reg z'_tgt * sign(rho_dag)), the top 1..10 removed cumulatively; called = p_dir_normal <= p* and the same sign.
          Also the share of sum_c z_reg z'_tgt from the top 1 / 5 / 10 clones.
Test 2  : clone bootstrap of the STATISTIC (not the test): B = 2,000 resamples of the 315 clones with replacement (seed 20261203); rho_dag_b, L_b; SDs fixed at the
          full-data values; per call: sign-flip rate of rho_dag and L, 95 % percentile CI, re-call rate = share of resamples with p_dir_normal(b) <= p*.
Output  : analysis_data/hpsc_cross_correlation/clone_robustness_bh0p1_calls_20261203/{calls.csv, per_call_summary.csv, loo_per_clone.csv.gz, topk_removal.csv,
          bootstrap_draws.csv.gz, settings.json}
Runtime : data loading ~1 min (sections 1-3 of random_standins_L_grnboost2.py, as the PDF-rule runs) + seconds; ~7 GB (the loading) -> SLURM."""
import functools, inspect, json, os, sys
import numpy as np, pandas as pd

if __name__ == "__main__":
    C = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024"
    for k_ in ("TEST", "HMATCH", "OUTSUFFIX", "NDRAW"): os.environ.pop(k_, None)
    sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
    import twinfer.inference.covariance_decomposition_z_scores as _czs
    _ORIG = _czs.clone_twin_stats_matrix
    if "include_singletons" in inspect.signature(_ORIG).parameters:   # as matched_null_pdf_rule_per_tf.py (sections 1-3 validation)
        _czs.clone_twin_stats_matrix = functools.partial(_ORIG, variance="package", include_singletons=True); print("pinned (sections 1-3 validation)", flush=True)
    src = open(f"{C}/random_standins_L_grnboost2.py").read(); cut = src.index("# 4. Stage I statistics"); assert "# 3. TF set and checks" in src[:cut]
    exec(compile(src[:cut], f"{C}/random_standins_L_grnboost2.py (sections 1-3)", "exec"))   # X, CL, uix, Z0, Z1 (M x genes), M, P, N ...
    from scipy.stats import norm
    MN = f"{N}/matched_null_20261122_newpkg_anycell"; OUT = f"{N}/clone_robustness_bh0p1_calls_20261203"; os.makedirs(OUT, exist_ok=True)
    B, SEED, FDR, KTOP = 2000, 20261203, 0.1, 10

    def bh(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q

    A = pd.read_csv(f"{MN}/pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz")
    A = A[A.pass_stage1_15h & (A.q_h0_x <= .5) & (A.q_h0_y <= .5)].reset_index(drop=True); n = len(A); assert n == 43733
    PT = np.r_[A.p_dir_fw.fillna(1).values, A.p_dir_rv.fillna(1).values]; q = bh(PT); pstar = float(PT[q <= FDR].max())
    rows = []
    for d, qq in (("fw", q[:n]), ("rv", q[n:])):
        for i in np.flatnonzero(qq <= FDR):
            r = A.iloc[i]; reg, tgt = (r.x, r.y) if d == "fw" else (r.y, r.x)
            rows.append(dict(x=r.x, y=r.y, dir=d, reg=reg, tgt=tgt, p_dir=r[f"p_dir_{d}"], p_rho_dag=r[f"p_rho_dag_{d}"], p_L=r[f"p_L_{d}"], p_L_normal=r[f"p_L_normal_{d}"],
                             rho_dag=r[f"rho_dag_{d}"], L=r[f"L_{d}"], k=r[f"k_{d}"], sigma_k=r[f"sigma_k_{d}"]))
    Cl = pd.DataFrame(rows); assert (int((Cl.dir == "fw").sum()), int((Cl.dir == "rv").sum())) == (21, 1), Cl.dir.value_counts()
    P(f"p* = {pstar:.3e}; {len(Cl)} calls"); Cl.to_csv(f"{OUT}/calls.csv", index=False)

    ri, ti = uix[Cl.reg].values, uix[Cl.tgt].values
    zr, zt, z1t = Z0[:, ri], Z0[:, ti], Z1[:, ti]                    # M x 22
    kk, sk = Cl.k.values, Cl.sigma_k.values; E = zr - kk * zt
    vp = lambda A_, w: (w[:, None] * A_ * A_).sum(0) / w.sum() - ((w[:, None] * A_).sum(0) / w.sum()) ** 2   # population variance with clone weights (counts)

    def stats(w):
        """rho_dag, L, p_rho, p_L, p_dir_normal for clone weights w (0/1 for leave-out, counts for the bootstrap)."""
        m = w.sum(); mu = lambda A_: (w[:, None] * A_).sum(0) / m
        rho, L, selft = mu(zr * z1t), mu(E * z1t), mu(zt * z1t)
        s_rho = np.sqrt(vp(zr, w) * vp(z1t, w) / (m - 1)); s_L = np.sqrt(vp(E, w) * vp(z1t, w) / (m - 1) + selft ** 2 * sk ** 2)
        p_r, p_l = 2 * norm.sf(np.abs(rho) / s_rho), 2 * norm.sf(np.abs(L) / s_L)
        return rho, L, p_r, p_l, np.where(np.sign(rho) == np.sign(L), np.maximum(p_r, p_l), 1.0), s_rho, s_L

    full = stats(np.ones(M)); rho0, L0, pr0, pl0, pd0, srho0, sL0 = full
    for a_, b_, nm in ((rho0, Cl.rho_dag, "rho_dag"), (L0, Cl.L, "L"), (pl0, Cl.p_L_normal, "p_L_normal")):
        d_ = float(np.max(np.abs(a_ - b_.values) / np.maximum(np.abs(b_.values), 1e-300))) if nm == "p_L_normal" else float(np.max(np.abs(a_ - b_.values)))
        P(f"check {nm} vs run: max {'rel ' if nm == 'p_L_normal' else ''}diff {d_:.2e}"); assert d_ < (1e-6 if nm == "p_L_normal" else 1e-9), nm
    P("full-data normal p_dir vs run p_dir (run = max with re-pairing):", np.round(pd0 / Cl.p_dir.values, 3).tolist())

    # test 1a: leave one clone out
    lo = []
    for c in range(M):
        w = np.ones(M); w[c] = 0; r_, l_, prr, pll, pdd, _, _ = stats(w)
        lo.append(pd.DataFrame(dict(call=np.arange(len(Cl)), clone=sh[c], rho_dag=r_, L=l_, p_rho=prr, p_L=pll, p_dir_normal=pdd)))
    LO = pd.concat(lo, ignore_index=True); LO.to_csv(f"{OUT}/loo_per_clone.csv.gz", index=False)
    # test 1b: remove the top-k contributing clones (in the call's sign) cumulatively
    contrib = zr * z1t * np.sign(rho0)                                   # M x 22, positive = supports the call
    tk = []
    for j in range(len(Cl)):
        o = np.argsort(-contrib[:, j])
        for kq in range(0, KTOP + 1):
            w = np.ones(M); w[o[:kq]] = 0; r_, l_, prr, pll, pdd, _, _ = stats(w)
            tk.append(dict(call=j, k_removed=kq, removed=";".join(map(str, sh[o[:kq]])), rho_dag=r_[j], L=l_[j], p_rho=prr[j], p_L=pll[j], p_dir_normal=pdd[j],
                           called=bool(pdd[j] <= pstar and np.sign(r_[j]) == np.sign(rho0[j]))))
    TK = pd.DataFrame(tk); TK.to_csv(f"{OUT}/topk_removal.csv", index=False)
    # test 2: bootstrap of the statistic (SDs fixed at the full data)
    rng = np.random.default_rng(SEED); bd = []
    for b in range(B):
        w = np.bincount(rng.integers(0, M, M), minlength=M).astype(float); m = w.sum(); mu = lambda A_: (w[:, None] * A_).sum(0) / m
        rb, lb = mu(zr * z1t), mu(E * z1t); prb, plb = 2 * norm.sf(np.abs(rb) / srho0), 2 * norm.sf(np.abs(lb) / sL0)
        bd.append(pd.DataFrame(dict(b=b, call=np.arange(len(Cl)), rho_dag=rb, L=lb, p_dir_normal_fixedSD=np.where(np.sign(rb) == np.sign(lb), np.maximum(prb, plb), 1.0))))
    BD = pd.concat(bd, ignore_index=True); BD.to_csv(f"{OUT}/bootstrap_draws.csv.gz", index=False)

    S = Cl[["reg", "tgt", "dir", "p_dir", "rho_dag", "L"]].copy(); S["p_dir_normal_full"] = pd0
    tot = contrib.sum(0); srt = -np.sort(-contrib, axis=0)
    for kq in (1, 5, 10): S[f"share_top{kq}_clones"] = srt[:kq].sum(0) / tot
    g = LO.groupby("call")
    S["loo_max_p_dir"] = g.p_dir_normal.max().values; S["loo_n_clones_uncall"] = g.apply(lambda d: int(((d.p_dir_normal > pstar) | (np.sign(d.rho_dag) != np.sign(rho0[d.name]))).sum())).values
    S["loo_min_abs_rho_ratio"] = (g.rho_dag.apply(lambda s: s.abs().min()).values / np.abs(rho0))
    first_lost = TK[~TK.called].groupby("call").k_removed.min(); S["topk_first_uncalled"] = [int(first_lost.get(j, -1)) for j in range(len(Cl))]   # -1 = still called after removing 10
    S["topk_p_dir_after5"] = TK[TK.k_removed == 5].sort_values("call").p_dir_normal.values
    gb = BD.groupby("call")
    S["boot_rho_flip"] = gb.apply(lambda d: float((np.sign(d.rho_dag) != np.sign(rho0[d.name])).mean())).values
    S["boot_L_flip"] = gb.apply(lambda d: float((np.sign(d.L) != np.sign(L0[d.name])).mean())).values
    S["boot_rho_lo"], S["boot_rho_hi"] = gb.rho_dag.quantile(.025).values, gb.rho_dag.quantile(.975).values
    S["boot_recall_rate"] = gb.p_dir_normal_fixedSD.apply(lambda s: float((s <= pstar).mean())).values
    S.to_csv(f"{OUT}/per_call_summary.csv", index=False); pd.set_option("display.width", 250)
    P("\n" + S.round(4).to_string(index=False))
    json.dump(dict(B=B, seed=SEED, FDR=FDR, p_star=pstar, M=int(M), KTOP=KTOP, note="k and sigma_k fixed; normal p only; bootstrap SDs fixed at full data"),
              open(f"{OUT}/settings.json", "w"), indent=1)
