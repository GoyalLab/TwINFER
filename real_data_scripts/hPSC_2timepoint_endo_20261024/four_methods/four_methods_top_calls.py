#!/usr/bin/env python3
"""NOT A FINAL FIGURE. Direction calls of TwINFER vs the top-N of GRNBoost2, GENIE3 and SCODE on the hPSC endo2 TF set. Writes the plot data of four_methods_top_calls.pdf.

Figure   : analysis_data/hpsc_final_plots_moved_20261204/four_methods_top_calls.pdf (plot_code/plot_four_methods_top_calls.py reads only the csv written here).
Data set : any-cell ChIP list, Stage I + heritable (hq 0.05): 1,257 TF-target pairs, 282 genes, pooled 0 h + 15 h cells.
Groups   : "40 calls" = 40 pairs; "13 calls" = Stage II (tw15_p_rho_Delta < 0.05, 189 pairs).
TwINFER  : PDF-rule BH (q <= 0.05) over both directions of the pairs (39 / 1 for 40 calls); for 13 calls the same BH on the 189 Stage II pairs (13 / 0).
GRNBoost2: all-gene fit, ChIP list restricted to TF -> non-TF targets as TwINFER (Lambert TFs; 1,762,626 of the 1,926,386 edges; [2026-11-26]): top 40 / top 13 among all of them (31 / 9 and 8 / 5).
SCODE    : FULL universe like GRNBoost2 (all-gene fit, the same 1,762,626 TF -> non-TF ChIP edges, score |A|, larger side): top 40 / top 13 among all edges (16 / 24 and 4 / 9).
GENIE3   : [2026-11-26] FULL universe like GRNBoost2 (all-gene fit = 60 combined target parts, 1,762,626 TF -> non-TF ChIP edges, importance / target column sum, larger side).
(old, 282-gene GENIE3:) score = importance / target column sum (GRNBoost2, GENIE3) or |A| (SCODE); a pair's direction = its larger side; top 40 among the 1,257 pairs, top 13 among the 189 Stage II pairs.
           40 is TwINFER's call count (a convention: the other methods have no p-value).
STATUS   : [2026-11-26] GRNBoost2, GENIE3 and SCODE all on the full universe (all-gene fits on the full ChIP list).
Inputs   : <root>/analysis_data/hpsc_cross_correlation/{comparison/anycell_hq005_tfpairs_pdf_calls.csv.gz, matched_null_20261122_newpkg_anycell/all_pairs.csv.gz, other_methods/...,
           comparison/scode_time_tests_anycell005/tf_pairs_<run>.csv}
Output   : <root>/final_figure_data/hpsc_data_analysis/plot_data/four_methods_top_calls_plot_data.csv   (columns: set, method, direction, calls)
           [2026-12-01] + four_methods_top_calls_noh_plot_data.csv: the same with NO h threshold (hq 0.5 set; Stage I 13 calls, Stage II 11 calls), block at the end.
           [2026-12-03] + four_methods_top_calls_noh_bh0p1_plot_data.csv (TwINFER BH 0.1). In both no-h blocks the others rank only ChIP edges with h0 > 0 in both genes (715,356).
Usage    : python four_methods_top_calls.py [old SCODE run name argument, now unused]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas.      Runtime: ~1 min."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5])); N0 = ROOT / "analysis_data/hpsc_cross_correlation"; N = N0 / "comparison"
OUT = ROOT / "final_figure_data/hpsc_data_analysis/plot_data"; OUT.mkdir(parents=True, exist_ok=True)
SCODE_RUN = sys.argv[1] if len(sys.argv) > 1 else "scode_ALL_dptclip_any005"
CHIP_LIST = Path("/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv")   # read only: full any-cell ChIP-Atlas edge list (2,406,559 edges)
INPUT = {"GRNBoost2": N0 / "other_methods/grnboost2/importance_ALL.npz",                       # all-gene fit (8,676 genes), pooled cells
         # "GENIE3": N0 / "other_methods/fit_anycell_tfonly_hq005_genie3/genie3/importance_ALL_combined.npz",   # [2026-11-26 replaced: 282-gene fit -> all-gene fit]
         "GENIE3": N0 / "other_methods/genie3_allgenes_universe/genie3/importance_ALL_combined.npz",   # all-gene fit (8,676 genes, 60 target parts summed: other_methods_genie3_combine_parts.py)
         # "SCODE": N / f"scode_time_tests_anycell005/tf_pairs_{SCODE_RUN}.csv"}   # [2026-11-26] replaced: SCODE now on the full universe like GRNBoost2
         "SCODE": N0 / "other_methods/scode/scode_ALL_dptclip_universe_niter100/meanA.txt"}   # all-gene fit (8,676 genes, clipped DPT, 100 iterations); genes = other_methods/inputs/scode_ALL_dptclip_universe/genes.txt

P = pd.read_csv(N / "anycell_hq005_tfpairs_pdf_calls.csv.gz"); assert len(P) == 1257
ALL_PAIRS = N0 / "matched_null_20261122_newpkg_anycell/all_pairs.csv.gz"
gate_col = pd.concat([ch[ch.set == "TF with its target"][["x", "y", "tw15_p_rho_Delta"]] for ch in pd.read_csv(ALL_PAIRS, usecols=["set", "x", "y", "tw15_p_rho_Delta"], chunksize=500000, low_memory=False)])
P = P.merge(gate_col, on=["x", "y"], how="left", validate="1:1"); gate = (P.tw15_p_rho_Delta < 0.05).values


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); return q


def twinfer_call(mask):
    """TwINFER PDF-rule calls (BH over both directions of the pairs in mask): (TF -> target, target -> TF) counts, each direction on its own."""
    n = int(mask.sum()); q = bh(np.r_[np.nan_to_num(P.p_dir_fw.values[mask], nan=1.0), np.nan_to_num(P.p_dir_rv.values[mask], nan=1.0)]); f, r = q[:n] <= .05, q[n:] <= .05
    # out = np.full(len(P), "none", object); idx = np.flatnonzero(mask); out[idx[f & ~r]] = "TF-first"; out[idx[r & ~f]] = "target-first"; return out   # [2026-11-26 replaced: both-way pairs were dropped]
    # [2026-11-26, user: 'if it passes, it passes - one direction, both'] each direction counts on its own (as the PDF): a pair passing both ways counts in both columns
    return int(f.sum()), int(r.sum())


def top_k(fw, rv, k):
    """(TF-first, target-first) among the k pairs with the largest larger-side score."""
    s = np.maximum(fw, rv); o = np.argsort(-s, kind="stable"); assert s[o[k - 1]] > s[o[k]], "tie at the cutoff"; m = np.zeros(len(fw), bool); m[o[:k]] = True
    return int((m & (fw > rv)).sum()), int((m & (rv > fw)).sum())


def share(fn):
    """Share scores (x -> y, y -> x) of every pair from a dense importance matrix."""
    Z = np.load(fn, allow_pickle=True); g = pd.Series(np.arange(len(Z["genes"])), index=list(Z["genes"])); I = Z["importance"].astype(float); tot = I.sum(0); tot[tot == 0] = 1
    ix, iy = g[P.x].values, g[P.y].values; return I[ix, iy] / tot[iy], I[iy, ix] / tot[ix]


# SC = pd.read_csv(INPUT["SCODE"]); assert (SC.x.values == P.x.values).all() and (SC.y.values == P.y.values).all()   # [2026-11-26] old 282-gene SCODE, replaced
# S = {"GENIE3": share(INPUT["GENIE3"]), "SCODE": (SC.A_fw.values, SC.A_rv.values)}
# S = {"GENIE3": share(INPUT["GENIE3"])}   # small-universe methods (pair-level scores); GENIE3 TEMPORARY until the all-gene fit is combined   # [2026-11-26 replaced: GENIE3 full universe below]
S = {}   # no small-universe method left
count = lambda lab: (int((lab == "TF-first").sum()), int((lab == "target-first").sum()))
res = {}
# GRNBoost2, UNFILTERED: all-gene fit, every edge of the full ChIP list with both genes in the fit (1,926,386 edges; no Stage I, no h filter); top 40 / top 13 among all of them
E = pd.read_csv(CHIP_LIST, sep="\t", header=None, names=["x", "y"]); Zg = np.load(INPUT["GRNBoost2"], allow_pickle=True); gg = pd.Series(np.arange(len(Zg["genes"])), index=list(Zg["genes"])); Ig = Zg["importance"].astype(float); tg = Ig.sum(0); tg[tg == 0] = 1
# E = E[E.x.isin(gg.index) & E.y.isin(gg.index) & (E.x != E.y)].drop_duplicates().reset_index(drop=True); assert len(E) == 1926386, len(E)   # [2026-11-26 replaced: TF -> non-TF only]
# [2026-11-26, user: restrict to TF -> non-TF targets, as TwINFER (pipeline step 2); also removes two-way TF-TF pairs (ties)]
LAMBERT = {l.strip().upper() for l in open(Path("/gpfs/projects/b1255/yscher/Transcriptomic Distance/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt")) if l.strip()}   # read only; the TF list of the pipeline
E = E[E.x.isin(gg.index) & E.y.isin(gg.index) & (E.x != E.y) & ~E.y.str.upper().isin(LAMBERT)].drop_duplicates().reset_index(drop=True); assert len(E) == 1762626, len(E)
ex, ey = gg[E.x].values, gg[E.y].values; gfw, grv = Ig[ex, ey] / tg[ey], Ig[ey, ex] / tg[ex]
res[("GRNBoost2", "40 calls")], res[("GRNBoost2", "13 calls")] = top_k(gfw, grv, 40), top_k(gfw, grv, 13); assert res[("GRNBoost2", "40 calls")] == (31, 9) and res[("GRNBoost2", "13 calls")] == (8, 5), res   # [2026-11-26 TF -> non-TF; was (28, 12) / (8, 5) on all 1,926,386 edges]
# SCODE, full universe: |A| of the all-gene fit on the same 1,762,626 TF -> non-TF ChIP edges as GRNBoost2 (x = TF; x -> y = |A[y, x]|, y -> x = |A[x, y]|); top 40 / top 13 among all of them
SG = open(N0 / "other_methods/inputs/scode_ALL_dptclip_universe/genes.txt").read().split(); sgi = pd.Series(np.arange(len(SG)), index=SG); assert (E.x.isin(sgi.index) & E.y.isin(sgi.index)).all()
f32 = INPUT["SCODE"].with_name("meanA_float32.npy")   # cache of meanA.txt (float32, read in chunks; text parse is slow)
if not f32.exists():
    Am = np.empty((len(SG), len(SG)), np.float32); r0 = 0
    for ch in pd.read_csv(INPUT["SCODE"], sep="\t", header=None, dtype=np.float32, chunksize=500): Am[r0:r0 + len(ch)] = ch.values; r0 += len(ch)
    assert r0 == len(SG); np.save(f32, Am)
Am = np.load(f32, mmap_mode="r"); sx, sy = sgi[E.x].values, sgi[E.y].values; sfw, srv = np.abs(Am[sy, sx]).astype(float), np.abs(Am[sx, sy]).astype(float)
res[("SCODE", "40 calls")], res[("SCODE", "13 calls")] = top_k(sfw, srv, 40), top_k(sfw, srv, 13); assert res[("SCODE", "40 calls")] == (16, 24) and res[("SCODE", "13 calls")] == (4, 9), res
# GENIE3, full universe: all-gene fit on the same 1,762,626 TF -> non-TF ChIP edges (share score as GRNBoost2); top 40 / top 13 among all of them
Ze = np.load(INPUT["GENIE3"], allow_pickle=True); assert list(Ze["genes"]) == list(Zg["genes"]); Ie = Ze["importance"].astype(float); te = Ie.sum(0); te[te == 0] = 1
efw, erv = Ie[ex, ey] / te[ey], Ie[ey, ex] / te[ex]; del Ie
res[("GENIE3", "40 calls")], res[("GENIE3", "13 calls")] = top_k(efw, erv, 40), top_k(efw, erv, 13)
for m, (fw, rv) in S.items():
    res[(m, "40 calls")] = top_k(fw, rv, 40); res[(m, "13 calls")] = top_k(np.where(gate, fw, 0.0), np.where(gate, rv, 0.0), 13)
# res[("TwINFER", "40 calls")], res[("TwINFER", "13 calls")] = count(twinfer_call(np.ones(len(P), bool))), count(twinfer_call(gate))   # [2026-11-26 replaced: twinfer_call returns the counts]
res[("TwINFER", "40 calls")], res[("TwINFER", "13 calls")] = twinfer_call(np.ones(len(P), bool)), twinfer_call(gate)
assert res[("TwINFER", "40 calls")] == (39, 1) and res[("TwINFER", "13 calls")] == (13, 0), res
rows = [dict(set=s, method=m, direction=d, calls=c[i]) for (m, s), c in res.items() for i, d in enumerate(["TF -> target", "target -> TF"])]
pd.DataFrame(rows).to_csv(OUT / "four_methods_top_calls_plot_data.csv", index=False); print(res)

# ---- top-K curves: fraction of TF -> target among the K largest larger-side scores of each method, K = 1 ... 1000 (each method on its own universe, no Stage II gate) ----
def tf_first_curve(fw, rv, ks):
    o = np.argsort(-np.maximum(fw, rv), kind="stable"); c = np.cumsum((fw > rv)[o]); return c[np.asarray(ks) - 1] / np.asarray(ks)


KS = np.arange(1, 1001); CURVE_INPUT = {"GRNBoost2": (gfw, grv), "GENIE3": (efw, erv), **S, "SCODE": (sfw, srv)}
curve = pd.concat([pd.DataFrame(dict(method=m, kind="top-K curve", K=KS, tf_first_fraction=tf_first_curve(fw, rv, KS))) for m, (fw, rv) in CURVE_INPUT.items()])
# all edges: fraction of TF -> target among ALL linked pairs of the method's universe (a pair is linked if either direction has a non-zero score; K = number of linked pairs)
allrows = []
for m, (fw, rv) in CURVE_INPUT.items():
    linked = (fw > 0) | (rv > 0); allrows.append(dict(method=m, kind="all edges", K=int(linked.sum()), tf_first_fraction=float((fw > rv)[linked].mean())))
allrows = pd.DataFrame(allrows); print(allrows)
pd.concat([curve, allrows]).to_csv(OUT / "four_methods_topk_curve_plot_data.csv", index=False)

# ---- [2026-12-01, user: "remake this plot with no-hthreshold"] NO h threshold: the hq 0.5 set (q_h0 <= 0.5 for TF and target = no h filter, h > 0 in both genes; job 3930150) ----
# TwINFER: PDF-rule BH (q <= 0.05) over both directions of the Stage I pairs (43,733) -> 13 calls (13 / 0), and of the Stage II pairs (tw15_p_rho_Delta < 0.05; 4,469) -> 11 calls (11 / 0).
# Others : top N of the same full-universe scores as above (1,762,626 TF -> non-TF ChIP edges; no h filter there already), N = TwINFER's call count (13 for Stage I, 11 for Stage II).
#          [2026-12-03 evening replaced: top N among the h0 > 0 ChIP edges (715,356), see OTH_H below]
# Output : plot_data/four_methods_top_calls_noh_plot_data.csv (columns: set, method, direction, calls; set = "Stage I" / "Stage II"; N column = number of calls). Same numbers as the hq 0.5 rows of four_methods_hthreshold_fraction_plot_data.csv.
AH = pd.read_csv(N0 / "matched_null_20261122_newpkg_anycell/pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz", usecols=["x", "y", "q_h0_x", "q_h0_y", "h0_x", "h0_y", "pass_stage1_15h", "p_dir_fw", "p_dir_rv"])
AH = AH[AH.pass_stage1_15h & (AH.q_h0_x <= 0.5) & (AH.q_h0_y <= 0.5)].merge(gate_col, on=["x", "y"], how="left", validate="1:1"); assert len(AH) == 43733 and (AH.h0_x > 0).all() and (AH.h0_y > 0).all()
# [2026-12-03 evening, user: "the other methods should also be restricted to h > 0 since that is for a technical reason, not a method-specific reason"]
# Others in BOTH no-h blocks: top N among the ChIP edges with h0 > 0 in TF AND target (715,356 of the 1,762,626 TF -> non-TF edges; h0 = twins-only 0 h heritability,
# h_new_vs_old.csv h0_new, the h of TwINFER's pairs). No Stage I / Stage II gate for the others (TwINFER's own steps). The hq 0.05 block above is unchanged.
_H0 = pd.read_csv(N0 / "matched_null_20261122_newpkg_anycell/h_new_vs_old.csv", index_col="gene").h0_new; assert E.x.isin(_H0.index).all() and E.y.isin(_H0.index).all(), "ChIP gene without h0"
HPOS = (_H0.reindex(E.x).values > 0) & (_H0.reindex(E.y).values > 0); assert int(HPOS.sum()) == 715356, int(HPOS.sum())
OTH_H = (("GRNBoost2", (gfw[HPOS], grv[HPOS])), ("GENIE3", (efw[HPOS], erv[HPOS])), ("SCODE", (sfw[HPOS], srv[HPOS])))
resh = {}
for st, d in (("Stage I", AH), ("Stage II", AH[AH.tw15_p_rho_Delta < 0.05])):
    n = len(d); q = bh(np.r_[np.nan_to_num(d.p_dir_fw.values, nan=1.0), np.nan_to_num(d.p_dir_rv.values, nan=1.0)]); c = (int((q[:n] <= .05).sum()), int((q[n:] <= .05).sum())); resh[("TwINFER", st)] = c; k = sum(c)
    # for m, (fw, rv) in (("GRNBoost2", (gfw, grv)), ("GENIE3", (efw, erv)), ("SCODE", (sfw, srv))): resh[(m, st)] = top_k(fw, rv, k)   # [2026-12-03 evening replaced: h > 0 edges]
    for m, (fw, rv) in OTH_H: resh[(m, st)] = top_k(fw, rv, k)
    print(f"no h threshold, {st}: {n} pairs, TwINFER {c} -> top {k}")
assert resh[("TwINFER", "Stage I")] == (13, 0) and resh[("TwINFER", "Stage II")] == (11, 0), resh
rows = [dict(set=s, method=m, direction=d, calls=c[i], N=sum(c)) for (m, s), c in resh.items() for i, d in enumerate(["TF -> target", "target -> TF"])]
pd.DataFrame(rows).to_csv(OUT / "four_methods_top_calls_noh_plot_data.csv", index=False); print(resh)

# ---- [2026-12-03, user: "no h filtered version for all the methods and increase the BH p-value to 0.1"] NO h threshold, TwINFER BH q <= 0.1 ----
# Same pairs and scores as the no-h block above; only the TwINFER BH level changes (0.05 -> 0.1). Others: top N of the full-universe scores (no h filter there), N = TwINFER's call count.
#          [2026-12-03 evening replaced: others = top N among the h0 > 0 ChIP edges (715,356), as the block above]
# Output : plot_data/four_methods_top_calls_noh_bh0p1_plot_data.csv (same columns as the no-h csv). Expected TwINFER: Stage I 21 / 1 (N 22), Stage II 13 / 1 (N 14).
resh1 = {}
for st, d in (("Stage I", AH), ("Stage II", AH[AH.tw15_p_rho_Delta < 0.05])):
    n = len(d); q = bh(np.r_[np.nan_to_num(d.p_dir_fw.values, nan=1.0), np.nan_to_num(d.p_dir_rv.values, nan=1.0)]); c = (int((q[:n] <= .1).sum()), int((q[n:] <= .1).sum())); resh1[("TwINFER", st)] = c; k = sum(c)
    # for m, (fw, rv) in (("GRNBoost2", (gfw, grv)), ("GENIE3", (efw, erv)), ("SCODE", (sfw, srv))): resh1[(m, st)] = top_k(fw, rv, k)   # [2026-12-03 evening replaced: h > 0 edges]
    for m, (fw, rv) in OTH_H: resh1[(m, st)] = top_k(fw, rv, k)
    print(f"no h threshold, BH 0.1, {st}: {n} pairs, TwINFER {c} -> top {k}")
assert resh1[("TwINFER", "Stage I")] == (21, 1) and resh1[("TwINFER", "Stage II")] == (13, 1), resh1
rows = [dict(set=s, method=m, direction=d, calls=c[i], N=sum(c)) for (m, s), c in resh1.items() for i, d in enumerate(["TF -> target", "target -> TF"])]
pd.DataFrame(rows).to_csv(OUT / "four_methods_top_calls_noh_bh0p1_plot_data.csv", index=False); print(resh1)
