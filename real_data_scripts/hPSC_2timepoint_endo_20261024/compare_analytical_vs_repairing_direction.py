#!/usr/bin/env python3
"""endo2 direction test: analytical vs scrambled (re-pairing) p-values, per tested pair and direction. NOT FINAL. [2026-11-19]

Input : <folder>/tested_pairs.csv.gz of direction_pipeline_endo2.py (version with rule (d), folder suffix _repairing).
Scrambled  : yscher's rule (d) as run in the pipeline: p(rho_dag) and p(L) from the clone re-pairings (p(L) also floored by the normal p with sigma_L).
Analytical : no re-pairing. p(rho_dag) = normal p with
               the package rule at expression cut f: sandwich SD when x and y are both expressed (> 0) in >= f of the cross-clone cells at 0 h and at 15 h,
               else the package SD 1 / sqrt(m - 1)  (f = 5 % is the package's MIN_EXPRESSED_FRACTION; other cuts are swept because 5 % may be too low);
             p(L) = normal p with sigma_L only. Direction p = max of the two, 1 when rho_dag and L have opposite signs.
# Both use one BH per level over both directions of every tested pair (TF + all stand-in sets), q <= 0.05, as the pipeline.   [2026-11-20 replaced]
Both use BH WITHIN EACH SET (TF, each stand-in scheme) over both directions of its pairs, per level, q <= 0.05 (user 2026-11-20; the pipeline's joint q is kept as q_repairing_joint).
Outputs (into <folder>/analytical_vs_repairing_<level>/):
  per_test.csv.gz       one row per pair x direction: expression fractions, rho_dag, sandwich / package / re-pairing null SDs, p and call of each variant
  calls_by_cut.csv      per cut f and set: calls of each variant, tests whose call is the same / differs
  sd_ratio_by_condition.csv   sandwich SD / null SD and package SD / null SD, binned by the lowest expressed fraction and the sign of rho_dag
  differing_tests.csv   the tests whose call differs between scrambled and analytical (cut 5 %), with the reason (which p moved)
usage: compare_analytical_vs_repairing_direction.py <folder> [stage1|stage12]
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import benjamini_hochberg
FOLD = sys.argv[1]; LEVEL = sys.argv[2] if len(sys.argv) > 2 else "stage1"; FDR = .05
CUTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
OUT = f"{FOLD}/analytical_vs_repairing_{LEVEL}"; os.makedirs(OUT, exist_ok=True)
T = pd.read_csv(f"{FOLD}/tested_pairs.csv.gz", low_memory=False)
if LEVEL == "stage12": T = T[T.stage2].reset_index(drop=True)
m = int(round(1 / T.sd_package.iloc[0] ** 2 + 1)); print(f"{len(T):,} tested pairs ({LEVEL}), m = {m}")

# one row per test (pair x direction); fw = first gene -> target, rv = target -> first gene
rows = []
for d_, lab in (("fw", "first gene -> target"), ("rv", "target -> first gene")):
    rows.append(pd.DataFrame({"set": T.set, "x": T.x, "y": T.y, "replaces_TF": T.replaces_TF, "direction": lab,
                              "frac_cross0_x": T.frac_cross0_x, "frac_cross0_y": T.frac_cross0_y, "frac_cross15_x": T.frac_cross15_x,
                              "frac_cross15_y": T.frac_cross15_y, "min_frac_cross": T.min_frac_cross,
                              "rho_dag": T[f"rho_dag_{d_}"], "L": T[f"L_{d_}"], "sd_sandwich": T[f"sd_dag_{d_}"], "sd_package": T.sd_package,
                              "sd_prod": T[f"sd_prod_{d_}"], "sd_null_repairing": T[f"null_sd_rho_dag_{d_}"], "mean_null_repairing": T[f"null_mean_rho_dag_{d_}"],
                              "sigma_L": T[f"sigma_L_{d_}"], "sd_null_L_repairing": T[f"null_sd_L_{d_}"],
                              "p_rho_dag_repairing": T[f"p_rho_dag_{d_}"], "p_L_repairing_or_normal": T[f"p_L_{d_}"], "p_L_normal": T[f"p_L_normal_{d_}"],
                              "p_dir_repairing": T[f"p_dir_{d_}"], "q_repairing": T[f"q_rep_{d_}_{LEVEL}"]}))
# D = pd.concat(rows, ignore_index=True); D["call_repairing"] = D.q_repairing <= FDR   # [2026-11-20 replaced: user: BH within each set]
D = pd.concat(rows, ignore_index=True)


def bh_by_set(p):
    """[2026-11-20, user] BH within each set (TF, each stand-in scheme) over both directions of its pairs, instead of one BH over all sets."""
    q = np.full(len(D), np.nan); p = np.nan_to_num(np.asarray(p, float), nan=1.)
    for s_ in D.set.unique():
        k = (D.set == s_).values; q[k] = benjamini_hochberg(p[k])
    return q


D["q_repairing_joint"] = D.q_repairing; D["q_repairing"] = bh_by_set(D.p_dir_repairing); D["call_repairing"] = D.q_repairing <= FDR
same_sign = np.sign(D.rho_dag) == np.sign(D.L)


def analytical(sd):
    p_r = 2 * norm.sf(np.abs(D.rho_dag) / sd); p_d = np.where(same_sign, np.maximum(p_r, D.p_L_normal), 1.)
    # return p_r, p_d, benjamini_hochberg(np.nan_to_num(p_d, nan=1.))   # [2026-11-20 replaced: BH within each set]
    return p_r, p_d, bh_by_set(p_d)


summ = []
for f in CUTS:
    sd = np.where(D.min_frac_cross >= f, D.sd_sandwich, D.sd_package); p_r, p_d, q = analytical(sd); c = q <= FDR; tg = f"{int(round(100 * f))}pct"
    D[f"sd_analytical_{tg}"], D[f"p_rho_dag_analytical_{tg}"], D[f"q_analytical_{tg}"], D[f"call_analytical_{tg}"] = sd, p_r, q, c
    for s_ in ["all"] + list(D.set.unique()):
        k = np.ones(len(D), bool) if s_ == "all" else (D.set == s_).values; r_ = D.call_repairing.values
        summ.append(dict(cut_expressed_fraction=f, set=s_, tests=int(k.sum()), tests_on_sandwich=int((k & (D.min_frac_cross >= f)).sum()),
                         calls_repairing=int((k & r_).sum()), calls_analytical=int((k & c).sum()), same_call=int((k & (c == r_)).sum()),
                         both_call=int((k & c & r_).sum()), only_analytical=int((k & c & ~r_).sum()), only_repairing=int((k & ~c & r_).sum()),
                         first_leads_repairing=int((k & r_ & (D.direction == "first gene -> target")).sum()),
                         target_leads_repairing=int((k & r_ & (D.direction == "target -> first gene")).sum()),
                         first_leads_analytical=int((k & c & (D.direction == "first gene -> target")).sum()),
                         target_leads_analytical=int((k & c & (D.direction == "target -> first gene")).sum())))
# extra variants for reference: sandwich everywhere, per-clone-product SD everywhere
for v_a, sdc in (("sandwich_everywhere", "sd_sandwich"), ("prod_everywhere", "sd_prod")):
    _, _, q = analytical(D[sdc].values); D[f"call_{v_a}"] = q <= FDR
    summ.append(dict(cut_expressed_fraction=v_a, set="all", tests=len(D), calls_repairing=int(D.call_repairing.sum()), calls_analytical=int(D[f"call_{v_a}"].sum()),
                     same_call=int((D[f"call_{v_a}"] == D.call_repairing).sum()), only_analytical=int((D[f"call_{v_a}"] & ~D.call_repairing).sum()),
                     only_repairing=int((~D[f"call_{v_a}"] & D.call_repairing).sum())))
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/calls_by_cut.csv", index=False)

# conditions: SD ratio to the re-pairing null, by lowest expressed fraction and sign of rho_dag
bins = [0, .05, .10, .15, .20, .30, .50, 1.01]; D["min_frac_bin"] = pd.cut(D.min_frac_cross, bins, right=False).astype(str)
D["rho_dag_sign"] = np.where(D.rho_dag < 0, "negative", "positive")
D["ratio_sandwich_to_null"], D["ratio_package_to_null"] = D.sd_sandwich / D.sd_null_repairing, D.sd_package / D.sd_null_repairing
D["log10_p_rho_dag_sandwich_over_repairing"] = np.log10(2 * norm.sf(np.abs(D.rho_dag) / D.sd_sandwich) / D.p_rho_dag_repairing)
C = D.groupby(["min_frac_bin", "rho_dag_sign"]).agg(tests=("x", "size"), median_ratio_sandwich_to_null=("ratio_sandwich_to_null", "median"),
                                                     q10_ratio_sandwich_to_null=("ratio_sandwich_to_null", lambda v: v.quantile(.1)),
                                                     median_ratio_package_to_null=("ratio_package_to_null", "median"),
                                                     pct_sandwich_sd_below_90pct_of_null=("ratio_sandwich_to_null", lambda v: 100 * (v < .9).mean()),
                                                     calls_repairing=("call_repairing", "sum"), calls_sandwich_everywhere=("call_sandwich_everywhere", "sum"),
                                                     calls_analytical_5pct=("call_analytical_5pct", "sum")).reset_index()
C.to_csv(f"{OUT}/sd_ratio_by_condition.csv", index=False)

# the tests whose call differs at the package cut (5 %), and why
dif = D[D.call_analytical_5pct != D.call_repairing].copy()
p_an = np.where(same_sign[dif.index], np.maximum(dif.p_rho_dag_analytical_5pct, dif.p_L_normal), 1.)
dif["p_dir_analytical_5pct"] = p_an
dif["moved"] = np.select([dif.p_rho_dag_analytical_5pct < dif.p_rho_dag_repairing, dif.p_rho_dag_analytical_5pct >= dif.p_rho_dag_repairing],
                         ["analytical p(rho_dag) smaller", "analytical p(rho_dag) larger"], "")
dif["sd_used_5pct"] = np.where(dif.min_frac_cross >= .05, "sandwich", "package 1/sqrt(m-1)")
dif.to_csv(f"{OUT}/differing_tests.csv", index=False)
D.to_csv(f"{OUT}/per_test.csv.gz", index=False, compression="gzip")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S[S.set == "all"].to_string(index=False)); print(); print(C.round(3).to_string(index=False)); print()
print(f"tests whose call differs at the 5 % cut: {len(dif)}"); print(dif[["set", "x", "y", "direction", "min_frac_cross", "rho_dag", "sd_sandwich", "sd_null_repairing",
                                                                       "p_rho_dag_repairing", "p_rho_dag_analytical_5pct", "call_repairing", "call_analytical_5pct", "sd_used_5pct"]].round(4).head(60).to_string(index=False))
