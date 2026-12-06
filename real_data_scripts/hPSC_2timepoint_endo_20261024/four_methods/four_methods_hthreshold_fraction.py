#!/usr/bin/env python3
"""NOT A FINAL FIGURE. Fraction of TF -> target among the calls of every method at each heritability threshold; every method is called for exactly as many pairs as TwINFER.

Figure   : analysis_data/hpsc_final_plots_moved_20261204/four_methods_hthreshold_fraction_stage1.pdf and _stage2.pdf (plot_code/plot_four_methods_hthreshold_fraction.py reads only the csv written here).
Data set : any-cell ChIP list, TF pairs, pooled 0 h + 15 h cells. Heritability threshold hq = pairs whose TF AND target have 0 h heritability q-value q_h0 <= hq (twins only), Stage I passed.
           hq = 0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3 (338 ... 6,406 pairs). Stage I = all pairs of the set; Stage II = pairs with tw15_p_rho_Delta < 0.05.
TwINFER  : PDF-rule direction p-values (p_dir_fw / p_dir_rv), BH q <= 0.05 over both directions of the pairs of the set; N(hq) = number of calls (TF -> target + target -> TF); fraction = TF -> target / N.
           The p-value of a pair does not depend on the set, so the file of the largest set (hq 0.3) is subset (checked identical to the saved 0.001-0.1 runs: same calls).
Others   : the N highest-scoring pairs of the method's full universe (same convention as four_methods_top_calls.py): GRNBoost2 and SCODE (all-gene fits) on the 1,762,626 TF -> non-TF ChIP edges (as TwINFER),
           score = larger side (GRNBoost2: importance / target column sum; SCODE: |A|); fraction = TF -> target among those N. GENIE3 [2026-11-26]: all-gene fit (60 combined target parts), share score as GRNBoost2, same ChIP edges.
Const    : scheme "const0.05" ("0.05 constant threshold", added 2026-11-26): the p cutoff p* of the hq 0.05 set (largest p called by BH over both directions of that set) is applied unchanged to every hq set (no BH per set).
           stages I and II use p_dir; stage "L" uses the L-statistic p-values (p_L_fw / p_L_rv, no sign-agreement rule) on the Stage I pairs. N = TwINFER's calls at that cutoff; the other methods take the top N as above.
Fixed N  : scheme "fixedN32" (added 2026-12-01): Stage I, TwINFER = the 32 smallest p_dir directions of each hq set (ties: p_L_normal), the others their top 32; same N at every hq.
All gates: scheme "p0.05_all_gates" (added 2026-11-26, user: "p=0.05 for all steps applied at one go"): raw p <= 0.05 at EVERY step at once, no BH: a direction is called when the pair passes the Stage II gate
           (tw15_p_rho_Delta < 0.05) AND p_L <= 0.05 AND p_dir <= 0.05 (p_dir = max(p_rho_dag, p_L) with the sign rule); a pair qualifying in both directions counts in both columns (N = number of directions). Same N-matched top pairs for the others.
Inputs   : <root>/analysis_data/hpsc_cross_correlation/{matched_null_20261122_newpkg_anycell/{pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz, all_pairs.csv.gz}, other_methods/...}
Output   : <root>/final_figure_data/hpsc_data_analysis/plot_data/four_methods_hthreshold_fraction_plot_data.csv   (columns: scheme, stage, hq, pairs, N, method, tf_to_target, target_to_tf, fraction)
Usage    : python four_methods_hthreshold_fraction.py       Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.   Requires: numpy, pandas.   Runtime: ~3 min, ~2 GB."""
import os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5])); N0 = ROOT / "analysis_data/hpsc_cross_correlation"; M0 = N0 / "matched_null_20261122_newpkg_anycell"
OUT = ROOT / "final_figure_data/hpsc_data_analysis/plot_data"; OUT.mkdir(parents=True, exist_ok=True)
CHIP_LIST = Path("/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv")   # read only
# HQS = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]   # [2026-11-26 replaced: + 0.5]
HQS = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]   # 0.5 = no h filter (q_h0 <= 0.5 for every gene), restricted to h > 0 in both genes (k = C_0h / h undefined at h = 0)
EXPECT = {("I", 0.001): (32, 0), ("I", 0.01): (29, 0), ("I", 0.02): (32, 1), ("I", 0.05): (39, 1), ("I", 0.1): (30, 2), ("I", 0.2): (27, 4), ("I", 0.3): (29, 3),     # checked against the saved runs / earlier tables
          ("II", 0.001): (12, 1), ("II", 0.01): (12, 0), ("II", 0.02): (12, 0), ("II", 0.05): (13, 0), ("II", 0.1): (15, 0), ("II", 0.2): (14, 1), ("II", 0.3): (14, 0)}


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q


def twinfer_counts(d):
    """(TF -> target, target -> TF) calls: BH q <= 0.05 over both directions of the pairs in d; each direction counts on its own (a pair passing both ways counts in both columns, as the PDF)."""
    n = len(d); q = bh(np.r_[np.nan_to_num(d.p_dir_fw.values, nan=1.0), np.nan_to_num(d.p_dir_rv.values, nan=1.0)]); f, r = q[:n] <= .05, q[n:] <= .05
    # return int((f & ~r).sum()), int((r & ~f).sum())   # [2026-11-26 replaced]
    return int(f.sum()), int(r.sum())   # [2026-11-26, user: 'if it passes, it passes - one direction, both'] each direction counts on its own (as the PDF): a pair passing both ways counts in both columns


def top_n(fw, rv, n):
    """(TF -> target, target -> TF) among the n pairs with the largest larger-side score; refuses a tie at the cutoff."""
    s = np.maximum(fw, rv); o = np.argsort(-s, kind="stable"); assert s[o[n - 1]] > s[o[n]], f"tie at the cutoff n = {n}"; m = np.zeros(len(fw), bool); m[o[:n]] = True
    return int((m & (fw > rv)).sum()), int((m & (rv > fw)).sum())


# ---- TwINFER ----
# A = pd.read_csv(M0 / "pdf_rule_per_tf_tfonly_q03/pairs.csv.gz"); A = A[A.pass_stage1_15h].copy(); assert len(A) == 6406   # [2026-11-26 replaced: q05hpos run covers 0.5]
A = pd.read_csv(M0 / "pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz"); A = A[A.pass_stage1_15h].copy(); assert len(A) == 43733 and (A.h0_x > 0).all() and (A.h0_y > 0).all()   # job 3930150: q_h0 <= 0.5, h > 0
gate = pd.concat([ch[ch.set == "TF with its target"][["x", "y", "tw15_p_rho_Delta"]] for ch in pd.read_csv(M0 / "all_pairs.csv.gz", usecols=["set", "x", "y", "tw15_p_rho_Delta"], chunksize=500000, low_memory=False)])
A = A.merge(gate, on=["x", "y"], how="left", validate="1:1")
rows, N = [], {}   # N keyed (scheme, stage, hq)
for st in ("I", "II"):
    for hq in HQS:
        d = A[(A.q_h0_x <= hq) & (A.q_h0_y <= hq)]; d = d[d.tw15_p_rho_Delta < 0.05] if st == "II" else d
        c = twinfer_counts(d); assert (st, hq) not in EXPECT or c == EXPECT[(st, hq)], (st, hq, c); N[("BH", st, hq)] = sum(c)
        rows.append(dict(scheme="BH", stage=st, hq=hq, pairs=len(d), N=sum(c), method="TwINFER", tf_to_target=c[0], target_to_tf=c[1]))
# ---- fixed cutoff: p* from the hq 0.05 set, the same p* for every hq set ----
EXPECT_C = {("I", 0.001): (23, 0), ("I", 0.01): (25, 0), ("I", 0.02): (29, 1), ("I", 0.05): (39, 1), ("I", 0.1): (45, 3), ("I", 0.2): (46, 7), ("I", 0.3): (50, 9),
            ("II", 0.001): (9, 0), ("II", 0.01): (11, 0), ("II", 0.02): (11, 0), ("II", 0.05): (13, 0), ("II", 0.1): (17, 0), ("II", 0.2): (18, 1), ("II", 0.3): (20, 1)}   # checked against the scratch run of 2026-11-26


def fixed_counts(d, pf, pr, ps):
    """(TF -> target, target -> TF) directions with p <= ps (each direction on its own)."""
    f, r = np.nan_to_num(d[pf].values, nan=1.0) <= ps, np.nan_to_num(d[pr].values, nan=1.0) <= ps
    # return int((f & ~r).sum()), int((r & ~f).sum())   # [2026-11-26 replaced]
    return int(f.sum()), int(r.sum())   # [2026-11-26, user: 'if it passes, it passes - one direction, both'] each direction counts on its own (as the PDF): a pair passing both ways counts in both columns


for st, pf, pr in (("I", "p_dir_fw", "p_dir_rv"), ("II", "p_dir_fw", "p_dir_rv"), ("L", "p_L_fw", "p_L_rv")):
    sel = lambda hq: (lambda d: d[d.tw15_p_rho_Delta < 0.05] if st == "II" else d)(A[(A.q_h0_x <= hq) & (A.q_h0_y <= hq)])
    d5 = sel(0.05); P5 = np.r_[np.nan_to_num(d5[pf].values, nan=1.0), np.nan_to_num(d5[pr].values, nan=1.0)]; ps = P5[bh(P5) <= .05].max(); print(f"fixed cutoff stage {st}: p* = {ps:.3g}")
    if st != "L": assert fixed_counts(d5, pf, pr, ps) == EXPECT[(st, 0.05)]   # the 0.05 set reproduces its own BH calls
    for hq in HQS:
        d = sel(hq); c = fixed_counts(d, pf, pr, ps)
        if st != "L" and (st, hq) in EXPECT_C: assert c == EXPECT_C[(st, hq)], (st, hq, c)
        N[("const0.05", st, hq)] = sum(c); rows.append(dict(scheme="const0.05", stage=st, hq=hq, pairs=len(d), N=sum(c), method="TwINFER", tf_to_target=c[0], target_to_tf=c[1], p_cut=ps))
# ---- all gates at raw p <= 0.05, no BH ----
for hq in HQS:
    d = A[(A.q_h0_x <= hq) & (A.q_h0_y <= hq)]; g = (d.tw15_p_rho_Delta < 0.05).values
    f = g & (d.p_L_fw.values <= .05) & (d.p_dir_fw.values <= .05); r = g & (d.p_L_rv.values <= .05) & (d.p_dir_rv.values <= .05); c = (int(f.sum()), int(r.sum())); print(f"all gates hq {hq}: pairs {len(d)}, qualify both ways {int((f & r).sum())}")   # a pair qualifying both ways counts in BOTH columns (user: 'keep both'); N = number of directions
    N[("p0.05_all_gates", "all", hq)] = sum(c); rows.append(dict(scheme="p0.05_all_gates", stage="all", hq=hq, pairs=len(d), N=sum(c), method="TwINFER", tf_to_target=c[0], target_to_tf=c[1], p_cut=0.05))
# ---- [2026-12-01, user: "keep the number of calls the same across the different h-filters - 32 or something"] fixed N = 32 at every hq, Stage I ----
# TwINFER: the 32 directions with the smallest p_dir in the hq set (each direction on its own, as the BH calls; a pair can give both); ties in p_dir (re-pairing p has
# resolution 1 / (draws + 1)) broken by the unfloored normal p of L (p_L_normal), then by name. The other methods take their top 32 as for every scheme (their universe does not depend on hq).
NFIX = 32


def fixed_n_counts(d, n):
    """(TF -> target, target -> TF) among the n directions with the smallest p_dir; also returns the p_dir at rank n and how many directions tie with it."""
    pdir = np.r_[np.nan_to_num(d.p_dir_fw.values, nan=1.0), np.nan_to_num(d.p_dir_rv.values, nan=1.0)]; pn = np.r_[np.nan_to_num(d.p_L_normal_fw.values, nan=1.0), np.nan_to_num(d.p_L_normal_rv.values, nan=1.0)]
    fw = np.r_[np.ones(len(d), bool), np.zeros(len(d), bool)]; o = np.lexsort((pn, pdir))[:n]; pc = pdir[o[-1]]
    return (int(fw[o].sum()), int((~fw[o]).sum())), pc, int((pdir == pc).sum()), int((pdir[o] == pc).sum())


for hq in HQS:
    d = A[(A.q_h0_x <= hq) & (A.q_h0_y <= hq)]; c, pc, nt, nin = fixed_n_counts(d, NFIX); N[("fixedN32", "I", hq)] = NFIX
    print(f"fixed N {NFIX}, hq {hq}: {len(d)} pairs, TwINFER {c}, p_dir at rank {NFIX} = {pc:.3g} ({nt} directions tie at that p, {nin} of them taken)")
    rows.append(dict(scheme="fixedN32", stage="I", hq=hq, pairs=len(d), N=NFIX, method="TwINFER", tf_to_target=c[0], target_to_tf=c[1], p_cut=pc))
# ---- [2026-12-02, user: "do the full test - just threshold the direction p-value by 0.05 instead of the BH-corrected"] raw p_dir <= 0.05 in every hq set (no BH);
# full PDF test (p_dir = max(p_rho_dag, p_L) with the sign rule), each direction on its own (a pair passing both ways counts in both columns). Stage I and Stage II as for BH.
for st in ("I", "II"):
    for hq in HQS:
        d = A[(A.q_h0_x <= hq) & (A.q_h0_y <= hq)]; d = d[d.tw15_p_rho_Delta < 0.05] if st == "II" else d
        c = fixed_counts(d, "p_dir_fw", "p_dir_rv", 0.05); N[("raw0.05", st, hq)] = sum(c)
        rows.append(dict(scheme="raw0.05", stage=st, hq=hq, pairs=len(d), N=sum(c), method="TwINFER", tf_to_target=c[0], target_to_tf=c[1], p_cut=0.05))
# ---- [2026-12-02, user: "too few calls - I want it to be slightly less conservative"] BH per hq set as scheme "BH" but at FDR 0.1 and 0.2 (raw 0.05 lets ~0.05 x 2 x pairs null calls in) ----
for fdr in (0.1, 0.2):
    for st in ("I", "II"):
        for hq in HQS:
            d = A[(A.q_h0_x <= hq) & (A.q_h0_y <= hq)]; d = d[d.tw15_p_rho_Delta < 0.05] if st == "II" else d; n = len(d)
            P_ = np.r_[np.nan_to_num(d.p_dir_fw.values, nan=1.0), np.nan_to_num(d.p_dir_rv.values, nan=1.0)]; q = bh(P_); f, r = q[:n] <= fdr, q[n:] <= fdr; c = (int(f.sum()), int(r.sum()))
            N[(f"BH{fdr:g}", st, hq)] = sum(c); rows.append(dict(scheme=f"BH{fdr:g}", stage=st, hq=hq, pairs=n, N=sum(c), method="TwINFER", tf_to_target=c[0], target_to_tf=c[1], p_cut=P_[q <= fdr].max() if (q <= fdr).any() else np.nan))
# ---- GRNBoost2 (all-gene fit) and SCODE (all-gene fit) on the full ChIP list ----
E = pd.read_csv(CHIP_LIST, sep="\t", header=None, names=["x", "y"]); Zg = np.load(N0 / "other_methods/grnboost2/importance_ALL.npz", allow_pickle=True); gg = pd.Series(np.arange(len(Zg["genes"])), index=list(Zg["genes"]))
# E = E[E.x.isin(gg.index) & E.y.isin(gg.index) & (E.x != E.y)].drop_duplicates().reset_index(drop=True); assert len(E) == 1926386   # [2026-11-26 replaced: TF -> non-TF only]
# [2026-11-26, user: restrict to TF -> non-TF targets, as TwINFER (pipeline step 2); also removes two-way TF-TF pairs (ties)]
LAMBERT = {l.strip().upper() for l in open(Path("/gpfs/projects/b1255/yscher/Transcriptomic Distance/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt")) if l.strip()}
E = E[E.x.isin(gg.index) & E.y.isin(gg.index) & (E.x != E.y) & ~E.y.str.upper().isin(LAMBERT)].drop_duplicates().reset_index(drop=True); assert len(E) == 1762626
Ig = Zg["importance"].astype(float); tg = Ig.sum(0); tg[tg == 0] = 1; ex, ey = gg[E.x].values, gg[E.y].values; SC = {"GRNBoost2": (Ig[ex, ey] / tg[ey], Ig[ey, ex] / tg[ex])}; del Ig
G3 = N0 / "other_methods/genie3_allgenes_universe/genie3/importance_ALL_combined.npz"
if G3.exists():   # GENIE3 is added once the 60 target parts are combined (other_methods_genie3_combine_parts.py)
    Ze = np.load(G3, allow_pickle=True); assert list(Ze["genes"]) == list(Zg["genes"])
    Ie = Ze["importance"].astype(float); te = Ie.sum(0); te[te == 0] = 1; SC["GENIE3"] = (Ie[ex, ey] / te[ey], Ie[ey, ex] / te[ex]); del Ie
else: print("WARNING: GENIE3 combined fit not found, GENIE3 left out:", G3)
SD = N0 / "other_methods/scode/scode_ALL_dptclip_universe_niter100"; SG = open(N0 / "other_methods/inputs/scode_ALL_dptclip_universe/genes.txt").read().split(); sgi = pd.Series(np.arange(len(SG)), index=SG)
Am = np.load(SD / "meanA_float32.npy", mmap_mode="r"); sx, sy = sgi[E.x].values, sgi[E.y].values; SC["SCODE"] = (np.abs(Am[sy, sx]).astype(float), np.abs(Am[sx, sy]).astype(float))   # x -> y = |A[y, x]|
for (sch, st, hq), n in N.items():
    for m, (fw, rv) in SC.items():
        c = top_n(fw, rv, n); rows.append(dict(scheme=sch, stage=st, hq=hq, pairs=np.nan, N=n, method=m, tf_to_target=c[0], target_to_tf=c[1]))
# ---- [2026-12-02, user: "yes do the three strata and plot"] three DISJOINT heritability strata (less heritable pairs are harder: nested sets let BH over the large low-h set bury the
# heritable pairs). Stratum by qm = max(q_h0_x, q_h0_y): S1 qm <= 0.001 (338 pairs), S2 0.001 < qm <= 0.05 (919), S3 qm > 0.05 (42,476); hq column = upper bound (0.001, 0.05, 0.5).
# TwINFER: BH over both directions of the stratum's pairs at FDR 0.1 / 0.2 (scheme strata_BH0.1 / strata_BH0.2), Stage I and Stage II (tw15_p_rho_Delta < 0.05).
# Others: top N pairs of the SAME stratum (N = TwINFER's calls), not of the full ChIP universe; stable sort, ties at the cutoff are reported (not refused: small sets).
A["qm"] = np.maximum(A.q_h0_x, A.q_h0_y); STRATA = ((0.001, A.qm <= 0.001), (0.05, (A.qm > 0.001) & (A.qm <= 0.05)), (0.5, A.qm > 0.05))
eix = pd.Series(np.arange(len(E)), index=pd.MultiIndex.from_frame(E[["x", "y"]])); ai = eix.reindex(pd.MultiIndex.from_frame(A[["x", "y"]])).values; assert not np.isnan(ai).any(), "TwINFER pair missing from ChIP universe"; A["eidx"] = ai.astype(int)
for fdr in (0.1, 0.2):
    for st in ("I", "II"):
        for hq, msk in STRATA:
            d = A[msk]; d = d[d.tw15_p_rho_Delta < 0.05] if st == "II" else d; n = len(d)
            P_ = np.r_[np.nan_to_num(d.p_dir_fw.values, nan=1.0), np.nan_to_num(d.p_dir_rv.values, nan=1.0)]; q = bh(P_); f, r = q[:n] <= fdr, q[n:] <= fdr; c = (int(f.sum()), int(r.sum())); Ns = sum(c); sch = f"strata_BH{fdr:g}"
            rows.append(dict(scheme=sch, stage=st, hq=hq, pairs=n, N=Ns, method="TwINFER", tf_to_target=c[0], target_to_tf=c[1], p_cut=P_[q <= fdr].max() if Ns else np.nan))
            for m, (fw, rv) in SC.items():
                if Ns == 0: rows.append(dict(scheme=sch, stage=st, hq=hq, pairs=n, N=0, method=m, tf_to_target=0, target_to_tf=0)); continue
                a_, b_ = fw[d.eidx.values], rv[d.eidx.values]; s_ = np.maximum(a_, b_); o = np.argsort(-s_, kind="stable")
                if Ns < n and s_[o[Ns - 1]] == s_[o[Ns]]: print(f"  tie at the cutoff: {sch} stage {st} stratum {hq} {m} N {Ns}")
                o = o[:Ns]; rows.append(dict(scheme=sch, stage=st, hq=hq, pairs=n, N=Ns, method=m, tf_to_target=int((a_[o] > b_[o]).sum()), target_to_tf=int((b_[o] > a_[o]).sum())))
            print(f"strata FDR {fdr} stage {st} stratum <= {hq}: pairs {n}, TwINFER {c}")
D = pd.DataFrame(rows); D["pairs"] = D.groupby(["scheme", "stage", "hq"]).pairs.transform("min").astype("Int64"); D["fraction"] = D.tf_to_target / (D.tf_to_target + D.target_to_tf)
assert (D.tf_to_target + D.target_to_tf == D.N).all(); D.to_csv(OUT / "four_methods_hthreshold_fraction_plot_data.csv", index=False)
pd.set_option("display.width", 250); print(D.pivot_table(index=["scheme", "stage", "hq", "N"], columns="method", values="fraction").round(2).to_string())
