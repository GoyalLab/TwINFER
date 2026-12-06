#!/usr/bin/env python3
"""endo2 cross-time direction pipeline, rebuilt from scratch with the choices of 2026-11-18. NOT FINAL.

 1. Clones : yscher's singletCode calls (min 4 UMI, dominance 50, diff 0; clone_by_singlet_category of clone_labels_union_umis.csv, read only), no size cap.
             Values = CP10k of the labelled cells (package rule: no raw counts). m = clones at both 0 h and 15 h.
 2. Pairs  : TF (Lambert list) -> non-TF target; both genes detected (> 0) in >= 5 % of the labelled cells at 0 h AND at 15 h; target not on exclusion list B;
             <list> = 'nochip' (every TF x every target) or 'anycell' (yscher's ChIP-Atlas list, experiments of any cell type, candidates_endo2_T15_all_anycell_std.tsv) or 'relevant' (ChIP-Atlas, 24 hESC/iPSC and hESC-derived endoderm/mesoderm cell types, peak >= 100,
             TSS +- 5 kb: candidates_endo2_T15_relevant.tsv).
 3. Stage I at 15 h : package z_rho (clone_twin_stats_matrix), BH over all pairs of step 2, q <= 0.05.
    Stage II at 15 h: Stage I and |z_rho_Delta| > 1.96 (no BH).
 4. Heritable at 0 h: one-sided p = P(Z > h / s), s = sqrt(sum_c 1/P_c) / N_t over the 0 h clones with >= 2 cells (P_c = pairs of clone c), BH over genes, q <= 0.05;
             both genes must be heritable.
 5. Controls (stand-ins): TFs with >= 1 Stage I pair and h(0 h) > 0.2, in order of decreasing h(0 h); each gets 3 non-TF genes (detected as in step 2, not the TF's own
             Stage I targets, each gene used once per scheme), put in the TF's place against the TF's Stage I targets; stand-in pairs go through steps 3-4 (BH over the
             stand-in pairs of the scheme). Schemes:
             'yscher 5-feature' : nearest on h(0 h), h(15 h) (weight 3 each), detection 0 h, detection 15 h, own rho_dag(g -> g) (weight 1 each), each / its sd over the pool
             'time-matched'     : nearest on h(0 h) and expression change (mean log1p CP10k 15 h - 0 h) / sd over both times, each / its sd over the pool
 6. Cross-time rho_dag(x -> y) (yscher's recipe): clone-weighted mid-ranks (cell weight 1/n_c) within each time over all labelled cells; weighted Pearson of x in the 0 h cell
             with y in the 15 h cell over every (0 h, 15 h) cell pair of a clone, each clone total weight 1.
             Sandwich SD (unit = clone): u_c = sum over the clone's cell pairs of (x~ y~ - r (x~^2 + y~^2) / 2) / (cell pairs of c), x~, y~ standardised with the
             weighted moments; Var(r) = var(u) / m.
 7. Direction, three rules (each within set x stage level):
    (a) L rule (yscher's figure): L(x -> y) = rho_dag(x -> y) - [C_0h(x, y) / h_y,0h] rho_dag(y -> y); z = sign(rho_15h) L sqrt(m - 1); BH over both directions;
        'x leads' = x -> y passes with z > 0 and y -> x does not.
    (b) gamma = |rho_dag(x -> y)| - |rho_dag(y -> x)|; z = gamma / delete-one-clone jackknife SD; BH, q <= 0.05; sign = direction. (sandwich z_gamma reported too)
    (c) z_dir per direction (package, variance='sandwich'): z_dir(x -> y) = (|rho_dag(x -> y)| - |C_15h(x, y)|) / sqrt(sd_dag^2 + sd_C^2), sd_C = package sandwich SD
        of C at 15 h (unit = 15 h clone with >= 2 cells); 'x leads' = z_dir(x -> y) > 1.96 and z_dir(y -> x) <= 1.96 (no BH).
        Check: clones that are both cross clones and 15 h twin clones make rho_dag and C dependent; z_dir_cov adds -2 sign(rho_dag) sign(C) cov(rho_dag, C)
        from the per-clone influence values.
    (d) [2026-11-19] yscher's re-pairing test (copied recipe: yscher_copy_endo2_direction_test_rho_dag_and_L.py = yscher's helpers/endo2_direction_test_rho_dag_and_L.py,
        PDF 'Direction of TF-target pairs from cross-sample twins', 2026-11-19): z, z' = standardised clone means of the ranks at 0 h / 15 h over the m cross clones;
        rho_dag = mean z z'; L = mean e z', e = z(x) - k z(y), k = C_0h / h_y,0h; p(rho_dag) = two-sided re-pairing p (env DRAWS, default 20000, (1 + count) / (DRAWS + 1));
        p(L) = max(re-pairing p with k fixed, normal p with sigma_L^2 = V_e V' / (m - 1) + rho_dag(y -> y)^2 sigma_k^2), sigma_k = delete-one-clone jackknife over the
        0 h clones with sisters; p(direction) = max(p(rho_dag), p(L)), 1 when rho_dag and L have opposite signs; BH over both directions of ALL tested pairs of the
        level, TF and every stand-in set together, q <= 0.05; x -> y called when that direction passes.
    Stand-in schemes changed 2026-11-19 (user): 'time-matched' = expression change only (h no longer used); new 'h-matched' = h(0 h) only, TFs with h(0 h) > 0.2
        only (yscher's PDF control).
    Stand-in pool changed 2026-11-20 (user): MT- genes, MALAT1, XACT, NEAT1, XIST, TSIX, RPL23AP7 removed from the stand-in pool (targets unchanged); folders get suffix _v2.
usage: direction_pipeline_endo2.py <nochip | relevant>      env TFS=comma list -> only these TFs (local test)
Output: analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline/<list>[_test]/{funnel,summary,by_gene,standins}.csv, tested_pairs.csv.gz
"""
import json, os, sys, time
import anndata as ad, h5py, numpy as np, pandas as pd
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import (clone_twin_stats_matrix, q_values_of_z_rho, benjamini_hochberg, weighted_ranks,
                                                                 CloneStructure, _gene_block)
LIST = sys.argv[1]; assert LIST in ("nochip", "relevant", "anycell");   # [2026-11-19 added anycell]
TFS = os.environ.get("TFS"); FDR, ZD, DET, H0MIN, NST = .05, 1.96, .05, .2, 3
t00 = time.time(); P = lambda *a: print(f"[{time.time() - t00:.0f}s]", *a, flush=True)
# B = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024"; OUT = f"{B}/direction_pipeline/{LIST}{'_test' if TFS else ''}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-19 replaced: STANDINS=all]
ALLST = os.environ.get("STANDINS") == "all"   # [2026-11-19] every tested TF gets stand-ins (heritable at 0 h, >= 1 Stage I pair with a heritable target); folder suffix _allstandins
# B = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024"; OUT = f"{B}/direction_pipeline/{LIST}{'_allstandins' if ALLST else ''}{'_test' if TFS else ''}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-19 replaced: _repairing folder]
HFILTER = os.environ.get("HFILTER", "1") != "0"   # [2026-11-19] HFILTER=0: no "both heritable at 0 h" filter, stand-ins for every TF with a Stage I pair (user: all TFs, all Stage I pairs)
# TAG = "_repairing"   # [2026-11-19] new stand-in schemes + re-pairing test (d) -> new folder, the earlier folders are kept   # [2026-11-19 replaced: + _noh]
# TAG = "_repairing" + ("" if HFILTER else "_noh")   # [2026-11-19 replaced: + _corr0]
CORR0 = os.environ.get("CORR0", "0") == "1"   # [2026-11-19, user] Stage I = correlated at 0 h AND 15 h (BH q <= 0.05 at each time, over the same pairs) with the same sign
# TAG = "_repairing" + ("" if HFILTER else "_noh") + ("_corr0" if CORR0 else "")   # [2026-11-20 replaced: stand-in pool fix -> new folders _v2, the running jobs keep the old ones]
TAG = "_repairing" + ("" if HFILTER else "_noh") + ("_corr0" if CORR0 else "") + "_v2"
# [2026-11-20, user: larger time-matched control] env NST = stand-ins per TF (default 3), ONLY = comma list of schemes to run (default all); folder suffix _<schemes>_nst<NST>
NST = int(os.environ.get("NST", "3")); ONLY = [x.strip() for x in os.environ.get("ONLY", "").split(",") if x.strip()]
if NST != 3 or ONLY: TAG += "_" + ("+".join(o.replace(" ", "").replace("-", "") for o in ONLY) if ONLY else "all") + f"_nst{NST}"
# B = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024"; OUT = f"{B}/direction_pipeline/{LIST}{'_allstandins' if ALLST else ''}{TAG}{'_test' if TFS else ''}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-19 replaced: user: results go to analysis_data/hpsc_cross_correlation]
B = f"{R}/analysis_data/hpsc_cross_correlation"; OUT = f"{B}/{LIST}{'_allstandins' if ALLST else ''}{TAG}{'_test' if TFS else ''}"; os.makedirs(OUT, exist_ok=True)
DRAWS = int(os.environ.get("DRAWS", "20000")); RNG = np.random.default_rng(20261119)   # yscher's seed
CHUNK = os.environ.get("CHUNK"); CI, CN = (int(v) for v in CHUNK.split("/")) if CHUNK else (0, 1)   # [2026-11-22] chunked run, see "if CHUNK:" below
if CHUNK: os.makedirs(f"{OUT}/chunks", exist_ok=True)
H = f"{R}/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes_barcodes2runs.h5ad"
YS = "/gpfs/projects/b1255/yscher/Transcriptomic Distance"      # read only
LAMBERT = {l.strip().upper() for l in open(f"{YS}/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}
EXCL = set(json.load(open(f"{R}/final_figure_data/real_data_analysis_and_melanoma/input_folder/exclusion_list_B.json"))["_union_all"])
# CAND = f"{R}/analysis_data/chip_candidates_yscher_recipe/candidates_endo2_T15_relevant.tsv"   # [2026-11-19 replaced: + anycell list]
CAND = {"relevant": f"{R}/analysis_data/chip_candidates_yscher_recipe/candidates_endo2_T15_relevant.tsv",
        "anycell": f"{YS}/exports/_probe_tmp/fanout_delta/candidates_endo2_T15_all_anycell_std.tsv"}.get(LIST)   # anycell: yscher's ChIP-Atlas list, any cell type (read only)
ALIAS = {"C": "rho_s", "sigma_C": "sigma_rho_s"}                  # the package is renaming C -> rho_s (2026-11-18); accept either name


def stats(Xm, Ym, clone, keys, **kw):
    """clone_twin_stats_matrix with the old key names (C, sigma_C) whichever names the package uses."""
    try:
        return clone_twin_stats_matrix(Xm, Ym, clone, keys=keys, **kw)
    except KeyError:
        out = clone_twin_stats_matrix(Xm, Ym, clone, keys=[ALIAS.get(k, k) for k in keys], **kw); return {k: out[ALIAS.get(k, k)] for k in keys}


funnel = []; F_ = lambda step, n, note="": (funnel.append(dict(step=step, n=n, note=note)), P(f"{step}: {n:,} {note}"))

# 1. clones, detection, expression ------------------------------------------------------------------------------------------------
with h5py.File(H, "r") as f:
    obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
    CLy = pd.read_csv(f"{YS}/exports/twinfer_2way_endo/merged_sidereaction/singletcode_sweep/min4_dom50_diff0/clone_labels_union_umis.csv", keep_default_na=False)
    assert (CLy.cell.values == obs.index.astype(str).values).all()
    lab, tp = CLy.clone_by_singlet_category.to_numpy(), obs.timepoint.astype(str).to_numpy()
    ROWS = {t: np.flatnonzero((tp == t) & (lab != "")) for t in ("T0", "T15")}; CL = {t: lab[ROWS[t]] for t in ROWS}
    det = {}
    for t, rr in ROWS.items():                                   # detection of every gene (sparse pass)
        cnt = np.zeros(len(genes))
        for r in rr: cnt[f["X/indices"][ptr[r]:ptr[r + 1]]] += 1
        det[t] = pd.Series(cnt / len(rr), index=genes)
    ok = (det["T0"] >= DET) & (det["T15"] >= DET); isTF = pd.Series(pd.Index(genes).str.upper().isin(LAMBERT), index=genes)
    tfs = np.array(sorted(genes[ok.values & isTF.values])); tgts = np.array(sorted(genes[ok.values & ~isTF.values & ~pd.Index(genes).isin(EXCL)]))
    if TFS: tfs = np.array([t for t in TFS.split(",") if t in set(tfs)])
    use = np.array(sorted(set(genes[ok.values]))); gpos = pd.Series(np.arange(len(genes)), index=genes); rem = -np.ones(len(genes), int); rem[gpos[use].values] = np.arange(len(use)); X = {}
    for t, rr in ROWS.items():
        Xt = np.zeros((len(rr), len(use)), np.float32)
        for k, r in enumerate(rr):
            a, b = ptr[r], ptr[r + 1]; J = f["X/indices"][a:b]; V = f["X/data"][a:b].astype(float); m = rem[J] >= 0; Xt[k, rem[J[m]]] = V[m] / V.sum() * 1e4
        X[t] = Xt
uix = pd.Series(np.arange(len(use)), index=use); sh = np.intersect1d(CL["T0"], CL["T15"]); M = len(sh)
F_("labelled cells 0 h", len(CL["T0"])); F_("labelled cells 15 h", len(CL["T15"])); F_("clones at both times (m)", M)
F_("genes detected >= 5 % at both times", len(use)); F_("TFs", len(tfs)); F_("non-TF targets", len(tgts), "(not on exclusion list B)")

# 2. candidate pairs
if LIST == "nochip":
    Cp = pd.DataFrame({"x": np.repeat(tfs, len(tgts)), "y": np.tile(tgts, len(tfs))})
else:
    Cp = pd.read_csv(CAND, sep="\t", header=None, names=["x", "y"]).drop_duplicates(); Cp = Cp[Cp.x.isin(set(tfs)) & Cp.y.isin(set(tgts)) & (Cp.x != Cp.y)]
Cp = Cp.reset_index(drop=True); F_("candidate pairs", len(Cp), f"({LIST}; {Cp.x.nunique()} TFs)")

# h at both times, heritable rule
hh = {}
for t in ("T0", "T15"):
    hv = np.zeros(len(use))
    for a in range(0, len(use), 1000): hv[a:a + 1000] = clone_twin_stats_matrix(X[t][:, a:a + 1000].astype(float), X[t][:, :1].astype(float), CL[t], keys=["h_x"])["h_x"].ravel()
    hh[t] = pd.Series(hv, index=use)
v = pd.Series(CL["T0"]).value_counts(); n2 = v[v >= 2].to_numpy(float); sxx = np.sqrt((1 / (n2 * (n2 - 1) / 2)).sum()) / len(n2)
her = set(use[benjamini_hochberg(norm.sf(hh["T0"].values / sxx)) <= FDR]); F_("heritable genes at 0 h", len(her), f"of {len(use):,} (s = {sxx:.4f})")


def stage12(D, label):
    """Stage I / II at 15 h for the pairs of D (BH over D)."""
    xs, ys = np.array(sorted(set(D.x))), np.array(sorted(set(D.y))); ix = pd.Series(np.arange(len(xs)), index=xs)[D.x].values; iy = pd.Series(np.arange(len(ys)), index=ys)[D.y].values
    out = {k: np.empty(len(D)) for k in ("rho", "z_rho", "z_rho_Delta")}
    for a in range(0, len(xs), 25):
        S = clone_twin_stats_matrix(X["T15"][:, uix[xs[a:a + 25]].values].astype(float), X["T15"][:, uix[ys].values].astype(float), CL["T15"], chunk_y=1000, keys=list(out))
        m = (ix >= a) & (ix < a + 25)
        for k in out: out[k][m] = S[k][ix[m] - a, iy[m]]
    D = D.assign(rho_15h=out["rho"], z_rho_15h=out["z_rho"], z_rho_Delta_15h=out["z_rho_Delta"]); D["q_rho_15h"] = q_values_of_z_rho(D.z_rho_15h.values)
    # D["stage1"] = D.q_rho_15h <= FDR; D["stage2"] = D.stage1 & (D.z_rho_Delta_15h.abs() > ZD)   # [2026-11-19 replaced: CORR0]
    if CORR0:                                                     # same rho / z_rho at 0 h (0 h clones), BH over the same pairs
        o0 = {k: np.empty(len(D)) for k in ("rho", "z_rho")}
        for a in range(0, len(xs), 25):
            S = clone_twin_stats_matrix(X["T0"][:, uix[xs[a:a + 25]].values].astype(float), X["T0"][:, uix[ys].values].astype(float), CL["T0"], chunk_y=1000, keys=list(o0))
            m = (ix >= a) & (ix < a + 25)
            for k in o0: o0[k][m] = S[k][ix[m] - a, iy[m]]
        D = D.assign(rho_0h=o0["rho"], z_rho_0h=o0["z_rho"]); D["q_rho_0h"] = q_values_of_z_rho(D.z_rho_0h.values)
        D["stage1"] = (D.q_rho_15h <= FDR) & (D.q_rho_0h <= FDR) & (np.sign(D.rho_0h) == np.sign(D.rho_15h))
        F_(f"{label}: correlated at 15 h", int((D.q_rho_15h <= FDR).sum())); F_(f"{label}: correlated at 0 h", int((D.q_rho_0h <= FDR).sum()))
    else:
        D["stage1"] = D.q_rho_15h <= FDR
    D["stage2"] = D.stage1 & (D.z_rho_Delta_15h.abs() > ZD)
    # F_(f"{label}: Stage I at 15 h", int(D.stage1.sum())); F_(f"{label}: Stage II at 15 h", int(D.stage2.sum()))   # [2026-11-19 replaced: CORR0 label]
    F_(f"{label}: Stage I {'(both times, same sign)' if CORR0 else 'at 15 h'}", int(D.stage1.sum())); F_(f"{label}: Stage II at 15 h", int(D.stage2.sum()))
    return D


Cp = stage12(Cp, "TF pairs"); S1 = Cp[Cp.stage1].copy()

# own cross-time correlation (stand-in feature) and cross-pair design ----------------------------------------------------------
Rk = {}
for t in ("T0", "T15"):
    w = 1 / pd.Series(CL[t]).map(pd.Series(CL[t]).value_counts()).values; Rk[t] = np.column_stack([weighted_ranks(X[t][:, q].astype(float), w) for q in range(len(use))]).astype(np.float32)
g0, g1 = pd.Series(np.arange(len(CL["T0"]))).groupby(CL["T0"]).indices, pd.Series(np.arange(len(CL["T15"]))).groupby(CL["T15"]).indices; a_, b_, w_, cc_ = [], [], [], []
for k, c in enumerate(sh):
    u, vv = np.meshgrid(g0[c], g1[c]); a_.append(u.ravel()); b_.append(vv.ravel()); w_.append(np.full(u.size, 1 / u.size)); cc_.append(np.full(u.size, k))
a_, b_, w_, cc_ = np.concatenate(a_), np.concatenate(b_), np.concatenate(w_), np.concatenate(cc_); XA, XB = Rk["T0"][a_].astype(float), Rk["T15"][b_].astype(float); del Rk
Gc = np.zeros((M, len(w_))); Gc[cc_, np.arange(len(w_))] = 1     # cross pair -> clone


def rdag(p, q, w, influence=False):
    """Weighted cross-time correlation of genes p (0 h) and q (15 h) over the cross pairs (weights w); with influence: also the per-clone u (M x pairs)."""
    w = w / w.sum(); ca, cb = XA[:, p] - w @ XA[:, p], XB[:, q] - w @ XB[:, q]
    with np.errstate(divide="ignore", invalid="ignore"):
        xa, xb = ca / np.sqrt(w @ (ca * ca)), cb / np.sqrt(w @ (cb * cb)); r = (w[:, None] * xa * xb).sum(0)
        if not influence: return r
        return r, Gc @ ((w * M)[:, None] * (xa * xb - r * (xa ** 2 + xb ** 2) / 2))


allidx = np.arange(len(use)); selfc = pd.Series(np.concatenate([rdag(allidx[a:a + 2000], allidx[a:a + 2000], w_) for a in range(0, len(use), 2000)]), index=use)
chg = np.empty(len(use))
for a in range(0, len(use), 1000):                               # in gene blocks (memory)
    l0, l1 = np.log1p(X["T0"][:, a:a + 1000].astype(float)), np.log1p(X["T15"][:, a:a + 1000].astype(float)); chg[a:a + 1000] = (l1.mean(0) - l0.mean(0)) / np.concatenate([l0, l1]).std(0)
CHG = pd.Series(chg, index=use)
P("own cross-time correlation and expression change done")

# 5. stand-ins ---------------------------------------------------------------------------------------------------------------
Fe = pd.DataFrame({"h0": hh["T0"], "h15": hh["T15"], "det0": det["T0"][use].values, "det15": det["T15"][use].values, "memory": selfc, "change": CHG})
# pool = Fe.loc[[g for g in tgts if g in Fe.index]].dropna()   # [2026-11-20 replaced, user: MALAT1 / XACT (and other technical genes) must not be stand-ins]
STANDIN_EXCL = lambda g: g.startswith("MT-") or g in ("MALAT1", "XACT", "NEAT1", "XIST", "TSIX", "RPL23AP7")   # mitochondrial, nuclear / X-inactivation lncRNAs, ribosomal pseudogene
pool = Fe.loc[[g for g in tgts if g in Fe.index and not STANDIN_EXCL(g)]].dropna(); F_("stand-in pool", len(pool), "(targets minus MT-, MALAT1, XACT, NEAT1, XIST, TSIX, RPL23AP7)")
# cand_tfs = sorted([t for t in S1.x.unique() if Fe.loc[t, "h0"] > H0MIN], key=lambda t: -Fe.loc[t, "h0"])   # [2026-11-19 replaced: STANDINS=all]
# if ALLST: cand_tfs = sorted(set(S1.x[S1.x.isin(her) & S1.y.isin(her)]), key=lambda t: -Fe.loc[t, "h0"])   # [2026-11-19 replaced: HFILTER=0]
if not HFILTER: cand_tfs = sorted(set(S1.x), key=lambda t: -Fe.loc[t, "h0"])   # every TF with a Stage I pair
elif ALLST: cand_tfs = sorted(set(S1.x[S1.x.isin(her) & S1.y.isin(her)]), key=lambda t: -Fe.loc[t, "h0"])
else: cand_tfs = sorted([t for t in S1.x.unique() if Fe.loc[t, "h0"] > H0MIN], key=lambda t: -Fe.loc[t, "h0"])
# SCHEMES = {"yscher 5-feature": pd.Series({"h0": 3., "h15": 3., "det0": 1., "det15": 1., "memory": 1.}), "time-matched": pd.Series({"h0": 1., "change": 1.})}   # [2026-11-19 replaced: user]
SCHEMES = {"yscher 5-feature": pd.Series({"h0": 3., "h15": 3., "det0": 1., "det15": 1., "memory": 1.}), "time-matched": pd.Series({"change": 1.}),   # time-matched: expression change only
           "h-matched": pd.Series({"h0": 1.})}                                                                                                    # yscher's PDF control
# [2026-11-20, user] 'expression-matched': twin-free control (no h, no memory): nearest on expression change and detection at 0 h and 15 h (each / its sd over the
# pool, weight 1), stand-ins drawn only from genes that pass the h filter (the same filter the TF pairs passed; h value not matched). Only with ONLY (default runs unchanged).
if "expression-matched" in ONLY: SCHEMES["expression-matched"] = pd.Series({"change": 1., "det0": 1., "det15": 1.})
if ONLY: SCHEMES = {k: v for k, v in SCHEMES.items() if k in ONLY}; assert len(SCHEMES) == len(ONLY), ONLY   # [2026-11-20] env ONLY
mrows, sets = [], {"TF with its target": S1.assign(replaces_TF="")}
for sc, Wt in SCHEMES.items():
    # f_ = Wt.index; sd = pool[f_].std(); used, rows = set(), []   # [2026-11-20 replaced: expression-matched draws from heritable genes only]
    # pool_s = pool[pool.index.isin(her)] if sc == "expression-matched" else pool   # [2026-11-21 replaced, user: no-h run = no h filter anywhere ("h is a twinfer feature")]
    pool_s = pool[pool.index.isin(her)] if (sc == "expression-matched" and HFILTER) else pool   # HFILTER=0: expression-matched stand-ins from the whole pool
    f_ = Wt.index; sd = pool_s[f_].std(); used, rows = set(), []
    # if sc == "expression-matched": F_("expression-matched stand-in pool (heritable at 0 h)", len(pool_s))   # [2026-11-21 replaced: label follows HFILTER]
    if sc == "expression-matched": F_("expression-matched stand-in pool " + ("(heritable at 0 h)" if HFILTER else "(no h filter: all pool genes)"), len(pool_s))
    # for t in cand_tfs:   # [2026-11-19 replaced: h-matched only for TFs with h(0 h) > 0.2, as yscher's PDF]
    for t in ([t for t in cand_tfs if Fe.loc[t, "h0"] > H0MIN] if sc == "h-matched" else cand_tfs):
        # own = set(S1.y[S1.x == t]); dd = ((((pool[f_] - Fe.loc[t, f_]) / sd) ** 2) * Wt).sum(1).drop(list(used | own), errors="ignore").sort_values(); pick = list(dd.index[:NST]); used.update(pick)   # [2026-11-20 replaced: pool_s]
        own = set(S1.y[S1.x == t]); dd = ((((pool_s[f_] - Fe.loc[t, f_]) / sd) ** 2) * Wt).sum(1).drop(list(used | own), errors="ignore").sort_values(); pick = list(dd.index[:NST]); used.update(pick)
        for rank, g in enumerate(pick):
            mrows.append(dict(scheme=sc, TF=t, standin=g, rank=rank, distance=dd[g], **{f"TF_{c}": Fe.loc[t, c] for c in Fe.columns}, **{f"standin_{c}": Fe.loc[g, c] for c in Fe.columns}))
            rows += [dict(x=g, y=y, replaces_TF=t) for y in sorted(own) if y != g]
    SP = stage12(pd.DataFrame(rows), f"stand-in pairs ({sc})"); sets[f"Stand-in ({sc})"] = SP[SP.stage1]
# MT = pd.DataFrame(mrows); MT.to_csv(f"{OUT}/standins.csv", index=False); F_("TFs given stand-ins", len(cand_tfs), "(every tested TF)" if ALLST else f"(h0 > {H0MIN})")   # [2026-11-22 replaced: chunk tasks write their own copy (no concurrent writes)]
MT = pd.DataFrame(mrows); MT.to_csv(f"{OUT}/chunks/standins_chunk{CI:02d}of{CN:02d}.csv" if CHUNK else f"{OUT}/standins.csv", index=False); F_("TFs given stand-ins", len(cand_tfs), "(every tested TF)" if ALLST else f"(h0 > {H0MIN})")

# 4. + 6. + 7. tested pairs and direction -----------------------------------------------------------------------------------------
# T = pd.concat([D.assign(set=k)[["set", "x", "y", "replaces_TF", "rho_15h", "z_rho_15h", "z_rho_Delta_15h", "q_rho_15h", "stage2"]] for k, D in sets.items()], ignore_index=True)   # [2026-11-19 replaced: + 0 h columns]
T = pd.concat([D.assign(set=k)[["set", "x", "y", "replaces_TF", "rho_15h", "z_rho_15h", "z_rho_Delta_15h", "q_rho_15h", "stage2"] + (["rho_0h", "z_rho_0h", "q_rho_0h"] if CORR0 else [])] for k, D in sets.items()], ignore_index=True)
T["heritable_x"], T["heritable_y"] = T.x.isin(her).values, T.y.isin(her).values   # [2026-11-19] kept so the h-filtered subset can be taken from an HFILTER=0 run
# T = T[T.x.isin(her) & T.y.isin(her)].reset_index(drop=True)   # [2026-11-19 replaced: HFILTER switch]
if HFILTER: T = T[T.heritable_x & T.heritable_y].reset_index(drop=True)
for k in sets: F_(f"{k}: Stage I + both heritable" if HFILTER else f"{k}: Stage I (no h filter; both heritable: {int(((T.set == k) & T.heritable_x & T.heritable_y).sum())})", int((T.set == k).sum()), f"(+ Stage II: {int(((T.set == k) & T.stage2).sum())})")
if CHUNK:                                                        # [2026-11-22] env CHUNK="i/n": keep the i-th of n contiguous blocks of tested pairs (order kept)
    T = T.iloc[np.array_split(np.arange(len(T)), CN)[CI]].reset_index(drop=True); F_(f"chunk {CI} of {CN}: tested pairs", len(T))
xi, yi = uix[T.x].values, uix[T.y].values; xa, ya = np.unique(xi), np.unique(yi); px, py = pd.Series(np.arange(len(xa)), index=xa)[xi].values, pd.Series(np.arange(len(ya)), index=ya)[yi].values
T["C_0h"] = stats(X["T0"][:, xa].astype(float), X["T0"][:, ya].astype(float), CL["T0"], ["C"])["C"][px, py]
S15 = stats(X["T15"][:, xa].astype(float), X["T15"][:, ya].astype(float), CL["T15"], ["C", "sigma_C"], variance="sandwich")
T["C_15h"], T["sd_C_15h"] = S15["C"][px, py], S15["sigma_C"][px, py]
T["h0_x"], T["h0_y"] = hh["T0"][T.x].values, hh["T0"][T.y].values; T["self_x"], T["self_y"] = selfc[T.x].values, selfc[T.y].values
fw, ufw = rdag(xi, yi, w_, True); rv, urv = rdag(yi, xi, w_, True); T["rho_dag_fw"], T["rho_dag_rv"] = fw, rv
T["sd_dag_fw"], T["sd_dag_rv"] = np.sqrt(ufw.var(0, ddof=1) / M), np.sqrt(urv.var(0, ddof=1) / M)
# (c) z_dir, package form, and the covariance check (influence of C per 15 h twin clone)
s15 = CloneStructure(CL["T15"]); tw_lab = np.unique(CL["T15"])[np.bincount(np.unique(CL["T15"], return_inverse=True)[1]) >= 2]
bx, by = _gene_block(s15, X["T15"][:, xa].astype(float)), _gene_block(s15, X["T15"][:, ya].astype(float)); Nt = s15.Nt
st = lambda b, k: b[k] / np.sqrt(b["M"] / Nt)
Xa, Xb, Ya, Yb = st(bx, "ra")[:, px], st(bx, "rb")[:, px], st(by, "ra")[:, py], st(by, "rb")[:, py]; wp = s15.wp[:, None]
Gp = np.zeros((Nt, len(s15.wp))); Gp[s15.twin_clone_of_pair, np.arange(len(s15.wp))] = 1
Cc = T.C_15h.values; uC = Gp @ (wp * 0.5 * (Xa * Yb + Xb * Ya)) - Cc * (Gp @ (wp * 0.5 * (Xa ** 2 + Xb ** 2)) + Gp @ (wp * 0.5 * (Ya ** 2 + Yb ** 2))) / 2
sdC_check = np.sqrt(uC.var(0, ddof=1) / Nt); P(f"sandwich SD of C, own vs package: max |diff| {np.nanmax(np.abs(sdC_check - T.sd_C_15h.values)):.2e}")
both = np.intersect1d(sh, tw_lab); ia_ = pd.Series(np.arange(M), index=sh)[both].values; ib_ = pd.Series(np.arange(Nt), index=tw_lab)[both].values
F_("clones that are cross clones and 15 h twin clones", len(both), f"of {M} / {Nt}")
for d_, r_, u_ in (("fw", fw, ufw), ("rv", rv, urv)):
    cov = ((u_[ia_] - u_.mean(0)) * (uC[ib_] - uC.mean(0))).sum(0) / (M * Nt); base = T[f"sd_dag_{d_}"] ** 2 + T.sd_C_15h ** 2
    T[f"z_dir_{d_}"] = (np.abs(r_) - np.abs(Cc)) / np.sqrt(base); T[f"z_dir_{d_}_cov"] = (np.abs(r_) - np.abs(Cc)) / np.sqrt(base - 2 * np.sign(r_) * np.sign(Cc) * cov)
# (a) L
# T["L_fw"] = T.rho_dag_fw - T.C_0h / T.h0_y * T.self_y; T["L_rv"] = T.rho_dag_rv - T.C_0h / T.h0_x * T.self_x; sq = np.sqrt(M - 1)   # [2026-11-19 replaced: k = 0 when h not significant]
# [2026-11-19, user] k = C_0h / h_target only when the target of the direction is heritable at 0 h (one-sided BH test above); otherwise k = 0 (no memory to remove,
# L = rho_dag). With HFILTER=1 every tested gene is heritable, so this changes nothing there; with HFILTER=0 it avoids k = C / 0 (h is floored at 0).
with np.errstate(divide="ignore", invalid="ignore"):
    T["k_L_fw"] = np.where(T.heritable_y, T.C_0h / T.h0_y, 0.); T["k_L_rv"] = np.where(T.heritable_x, T.C_0h / T.h0_x, 0.)
T["L_fw"] = T.rho_dag_fw - T.k_L_fw * T.self_y; T["L_rv"] = T.rho_dag_rv - T.k_L_rv * T.self_x; sq = np.sqrt(M - 1)
T["z_L_fw"], T["z_L_rv"] = np.sign(T.rho_15h) * T.L_fw * sq, np.sign(T.rho_15h) * T.L_rv * sq
# (b) gamma: jackknife and sandwich
T["gamma"] = np.abs(fw) - np.abs(rv); jk = np.empty((M, len(T)))
for k in range(M):
    w = np.where(cc_ == k, 0., w_); jk[k] = np.abs(rdag(xi, yi, w)) - np.abs(rdag(yi, xi, w))
T["sd_gamma_jackknife"] = np.sqrt((M - 1) / M * ((jk - jk.mean(0)) ** 2).sum(0)); T["z_gamma"] = T.gamma / T.sd_gamma_jackknife
T["z_gamma_sandwich"] = T.gamma / np.sqrt((np.sign(fw) * ufw - np.sign(rv) * urv).var(0, ddof=1) / M)
# (d) [2026-11-19] yscher's re-pairing test, following yscher_copy_endo2_direction_test_rho_dag_and_L.py line by line
Iw = Gc * w_[None, :]; Iw = Iw / Iw.sum(1, keepdims=True)                                     # clone mean over the clone's cross cell pairs
std_ = lambda A: (Iw @ A - (Iw @ A).mean(0)) / np.sqrt((Iw @ (A * A)).mean(0) - (Iw @ A).mean(0) ** 2)
Z0, Z1 = std_(XA), std_(XB)
# kf, kr = (T.C_0h / T.h0_y).values, (T.C_0h / T.h0_x).values   # [2026-11-19 replaced: k = 0 when h not significant]
kf, kr = T.k_L_fw.values, T.k_L_rv.values; hy_ok, hx_ok = T.heritable_y.values, T.heritable_x.values
f_d, r_d = (Z0[:, xi] * Z1[:, yi]).mean(0), (Z0[:, yi] * Z1[:, xi]).mean(0); sx_d, sy_d = (Z0[:, xi] * Z1[:, xi]).mean(0), (Z0[:, yi] * Z1[:, yi]).mean(0)
assert np.allclose(f_d, fw, atol=1e-6) and np.allclose(r_d, rv, atol=1e-6) and np.allclose(sy_d, T.self_y, atol=1e-5), "z form of rho_dag != weighted-pair form"
Ef, Er = Z0[:, xi] - kf * Z0[:, yi], Z0[:, yi] - kr * Z0[:, xi]; Lf, Lr = (Ef * Z1[:, yi]).mean(0), (Er * Z1[:, xi]).mean(0)
assert np.allclose(Lf, T.L_fw, atol=1e-6) and np.allclose(Lr, T.L_rv, atol=1e-6)
# sigma_k: delete-one-clone jackknife over the 0 h clones with sisters (k recomputed with the module on the remaining 0 h cells)
vc0 = pd.Series(CL["T0"]).value_counts(); sis = vc0.index[vc0 >= 2].to_numpy(); KF, KR = np.empty((len(sis), len(T))), np.empty((len(sis), len(T)))
for j, c in enumerate(sis):
    k_ = CL["T0"] != c; r_ = stats(X["T0"][k_][:, xa].astype(float), X["T0"][k_][:, ya].astype(float), CL["T0"][k_], ["C", "h_x", "h_y"]); c_ = r_["C"][px, py]
    # with np.errstate(divide="ignore", invalid="ignore"): KF[j], KR[j] = c_ / r_["h_y"][px, py], c_ / r_["h_x"][px, py]   # [2026-11-19 replaced: k fixed at 0 -> sigma_k 0]
    with np.errstate(divide="ignore", invalid="ignore"): KF[j], KR[j] = np.where(hy_ok, c_ / r_["h_y"][px, py], 0.), np.where(hx_ok, c_ / r_["h_x"][px, py], 0.)
    if j % 100 == 0: P(f"  sigma_k jackknife clone {j}/{len(sis)}")
bad = ~(np.isfinite(KF) & np.isfinite(KR)); T["k_undefined_in_a_deletion"] = bad.any(0)


def jk_(A):
    A = np.where(np.isfinite(A), A, np.nan); c = np.isfinite(A).sum(0); return np.sqrt((c - 1) / c * np.nansum((A - np.nanmean(A, 0)) ** 2, 0))


skf, skr = jk_(KF), jk_(KR); P(f"sigma_k jackknife done; k undefined in a deletion for {int(bad.any(0).sum())} pairs")
ge = {k: np.zeros(len(T), np.int64) for k in ("f", "r", "Lf", "Lr")}; Z0x, Z0y = Z0[:, xi], Z0[:, yi]
s1_, s2_ = {k: np.zeros(len(T)) for k in ge}, {k: np.zeros(len(T)) for k in ge}   # [2026-11-19] mean / SD of each statistic over the re-pairings (analytical vs scrambled)
for d in range(DRAWS):
    Zp = Z1[RNG.permutation(M)]; zy, zx = Zp[:, yi], Zp[:, xi]
    # ge["f"] += np.abs((Z0x * zy).mean(0)) >= np.abs(f_d); ge["r"] += np.abs((Z0y * zx).mean(0)) >= np.abs(r_d)   # [2026-11-19 replaced: also keep null moments]
    # ge["Lf"] += np.abs((Ef * zy).mean(0)) >= np.abs(Lf); ge["Lr"] += np.abs((Er * zx).mean(0)) >= np.abs(Lr)
    nul = {"f": (Z0x * zy).mean(0), "r": (Z0y * zx).mean(0), "Lf": (Ef * zy).mean(0), "Lr": (Er * zx).mean(0)}; obs_ = {"f": f_d, "r": r_d, "Lf": Lf, "Lr": Lr}
    for k_n, v_n in nul.items(): ge[k_n] += np.abs(v_n) >= np.abs(obs_[k_n]); s1_[k_n] += v_n; s2_[k_n] += v_n * v_n
    if d % 2000 == 0: P(f"  re-pairing draw {d}/{DRAWS}")
for k_n, c_n in (("f", "rho_dag_fw"), ("r", "rho_dag_rv"), ("Lf", "L_fw"), ("Lr", "L_rv")):
    mu_n = s1_[k_n] / DRAWS; T[f"null_mean_{c_n}"], T[f"null_sd_{c_n}"] = mu_n, np.sqrt(np.maximum(s2_[k_n] / DRAWS - mu_n ** 2, 0))
# check of the scramble: re-pairing whole clones has the exact null mean (1/m) sum a * mean b = 0 (z centred) and the exact null SD sqrt(var(a) var(b) / (m - 1))
# (a = 0 h clone values, b = 15 h clone values, population variances over clones); null_sd_* / exact_sd_* must be 1 up to Monte Carlo noise
vp_ = lambda A: (A * A).mean(0) - A.mean(0) ** 2
for c_n, a_n, b_n in (("rho_dag_fw", Z0x, Z1[:, yi]), ("rho_dag_rv", Z0y, Z1[:, xi]), ("L_fw", Ef, Z1[:, yi]), ("L_rv", Er, Z1[:, xi])):
    T[f"exact_sd_{c_n}"] = np.sqrt(vp_(a_n) * vp_(b_n) / (M - 1)); T[f"exact_mean_{c_n}"] = a_n.mean(0) * b_n.mean(0)
    P(f"scramble check {c_n}: null SD / exact SD median {np.nanmedian(T[f'null_sd_{c_n}'] / T[f'exact_sd_{c_n}']):.4f}, "
      f"max |null mean - exact mean| {np.nanmax(np.abs(T[f'null_mean_{c_n}'] - T[f'exact_mean_{c_n}'])):.2e}")
pp = {k: (1 + v_) / (DRAWS + 1) for k, v_ in ge.items()}; var_ = lambda A: (A * A).mean(0) - A.mean(0) ** 2
sLf, sLr = np.sqrt(var_(Ef) * var_(Z1[:, yi]) / (M - 1) + sy_d ** 2 * skf ** 2), np.sqrt(var_(Er) * var_(Z1[:, xi]) / (M - 1) + sx_d ** 2 * skr ** 2)
pLf, pLr = np.maximum(pp["Lf"], 2 * norm.sf(np.abs(Lf) / sLf)), np.maximum(pp["Lr"], 2 * norm.sf(np.abs(Lr) / sLr))
T["k_fw"], T["k_rv"], T["sigma_k_fw_jackknife"], T["sigma_k_rv_jackknife"] = kf, kr, skf, skr
T["p_rho_dag_fw"], T["p_rho_dag_rv"], T["p_L_fw"], T["p_L_rv"] = pp["f"], pp["r"], pLf, pLr
T["p_dir_fw"] = np.where(np.sign(f_d) == np.sign(Lf), np.maximum(pp["f"], pLf), 1.); T["p_dir_rv"] = np.where(np.sign(r_d) == np.sign(Lr), np.maximum(pp["r"], pLr), 1.)
# [2026-11-19] analytical variant of (d): no re-pairing. rho_dag: normal p with the sandwich SD (sd_dag_*) and, as a second form, the SD of the per-clone
# products z_c z'_c / sqrt(m) (the form yscher's PDF calls too small); L: normal p with sigma_L only. Same max / sign rule and the same joint BH.
T["sd_prod_fw"], T["sd_prod_rv"] = (Z0x * Z1[:, yi]).std(0, ddof=1) / np.sqrt(M), (Z0y * Z1[:, xi]).std(0, ddof=1) / np.sqrt(M)
T["sigma_L_fw"], T["sigma_L_rv"] = sLf, sLr; T["p_L_normal_fw"], T["p_L_normal_rv"] = 2 * norm.sf(np.abs(Lf) / sLf), 2 * norm.sf(np.abs(Lr) / sLr)
# package rule (covariance_decomposition_z_scores.py, variance='sandwich', 2026-11-19): when x or y is expressed (> 0) in fewer than MIN_EXPRESSED_FRACTION (5 %)
# of the cross-group cells at either time, sigma_dag = 1 / sqrt(N_cross - 1) (N_cross = cross clones) instead of the sandwich SD. The fractions are kept so the
# cut can be moved later (user: 5 % may be too low).
inx0, inx15 = np.isin(CL["T0"], sh), np.isin(CL["T15"], sh)
for c_n, gi_ in (("x", xi), ("y", yi)):
    T[f"frac_cross0_{c_n}"], T[f"frac_cross15_{c_n}"] = (X["T0"][inx0][:, gi_] > 0).mean(0), (X["T15"][inx15][:, gi_] > 0).mean(0)
T["min_frac_cross"] = T[["frac_cross0_x", "frac_cross0_y", "frac_cross15_x", "frac_cross15_y"]].min(1); T["sd_package"] = 1 / np.sqrt(M - 1)
for d_ in ("fw", "rv"): T[f"sd_pkgfallback_{d_}"] = np.where(T.min_frac_cross >= 0.05, T[f"sd_dag_{d_}"], T.sd_package)
# for v_a, sdc in (("sandwich", "sd_dag"), ("prod", "sd_prod")):   # [2026-11-19 replaced: + package fallback (user)]
for v_a, sdc in (("pkgfallback", "sd_pkgfallback"), ("sandwich", "sd_dag"), ("prod", "sd_prod")):
    for d_, r_, L_ in (("fw", f_d, Lf), ("rv", r_d, Lr)):
        T[f"p_rho_dag_{v_a}_{d_}"] = 2 * norm.sf(np.abs(r_) / T[f"{sdc}_{d_}"].values)
        T[f"p_dir_{v_a}_{d_}"] = np.where(np.sign(r_) == np.sign(L_), np.maximum(T[f"p_rho_dag_{v_a}_{d_}"].values, T[f"p_L_normal_{d_}"].values), 1.)
for c_n, gcol in (("x", T.x), ("y", T.y)):                        # detection, to see where the variants differ
    T[f"det0_{c_n}"], T[f"det15_{c_n}"] = det["T0"][gcol].values, det["T15"][gcol].values
if CHUNK:                                                        # [2026-11-22, user: "make this a short job by splitting"] chunk task: tested pairs only, calls by
    CH = f"{OUT}/chunks"; os.makedirs(CH, exist_ok=True)         # direction_pipeline_endo2_combine_chunks.py over all chunks (the re-pairing RNG is used only in the draw
    T.to_csv(f"{CH}/tested_pairs_chunk{CI:02d}of{CN:02d}.csv.gz", index=False, compression="gzip")   # loop, so every chunk sees the same permutations as one run)
    pd.DataFrame(funnel).to_csv(f"{CH}/funnel_chunk{CI:02d}of{CN:02d}.csv", index=False); P("chunk written", CI, "of", CN, len(T), "pairs"); sys.exit(0)
# calls within set x stage level
LEVELS = {"Stage I": np.ones(len(T), bool), "Stage I + II": T.stage2.values}; calls = []
for lv, keep in LEVELS.items():                                  # (d): one BH per level over every tested pair, TF and all stand-in sets together (yscher)
    tag = "stage1" if lv == "Stage I" else "stage12"; nk = int(keep.sum()); q = benjamini_hochberg(np.nan_to_num(np.r_[T.p_dir_fw.values[keep], T.p_dir_rv.values[keep]], nan=1.))
    T.loc[keep, f"q_rep_fw_{tag}"], T.loc[keep, f"q_rep_rv_{tag}"] = q[:nk], q[nk:]
    for v_a in ("pkgfallback", "sandwich", "prod"):               # [2026-11-19] analytical variants, same joint BH
        q = benjamini_hochberg(np.nan_to_num(np.r_[T[f"p_dir_{v_a}_fw"].values[keep], T[f"p_dir_{v_a}_rv"].values[keep]], nan=1.))
        T.loc[keep, f"q_{v_a}_fw_{tag}"], T.loc[keep, f"q_{v_a}_rv_{tag}"] = q[:nk], q[nk:]
for lv, keep in LEVELS.items():
    for s_ in T.set.unique():
        m = (T.set.values == s_) & keep; n = int(m.sum())
        if n == 0: continue
        zf, zr = T.z_L_fw.values[m], T.z_L_rv.values[m]; q = benjamini_hochberg(np.nan_to_num(2 * norm.sf(np.abs(np.r_[zf, zr])), nan=1)); pf, pr = (q[:n] <= FDR) & (zf > 0), (q[n:] <= FDR) & (zr > 0)
        cL = np.select([pf & ~pr, pr & ~pf, pf & pr], ["first leads", "target leads", "both"], "none")
        qg = benjamini_hochberg(np.nan_to_num(2 * norm.sf(np.abs(T.z_gamma.values[m])), nan=1)); gm = T.gamma.values[m]
        cG = np.select([(qg <= FDR) & (gm > 0), (qg <= FDR) & (gm < 0)], ["first leads", "target leads"], "none")
        df_, dr_ = T.z_dir_fw.values[m] > ZD, T.z_dir_rv.values[m] > ZD; cD = np.select([df_ & ~dr_, dr_ & ~df_, df_ & dr_], ["first leads", "target leads", "both"], "none")
        dfc, drc = T.z_dir_fw_cov.values[m] > ZD, T.z_dir_rv_cov.values[m] > ZD; cDc = np.select([dfc & ~drc, drc & ~dfc, dfc & drc], ["first leads", "target leads", "both"], "none")
        tag = "stage1" if lv == "Stage I" else "stage12"
        rf, rr = T[f"q_rep_fw_{tag}"].values[m] <= FDR, T[f"q_rep_rv_{tag}"].values[m] <= FDR; cR = np.select([rf & ~rr, rr & ~rf, rf & rr], ["first leads", "target leads", "both"], "none")
        # for col, val in ((f"call_L_{tag}", cL), (f"call_gamma_{tag}", cG), (f"call_zdir_{tag}", cD), (f"call_zdir_cov_{tag}", cDc)): T.loc[m, col] = val   # [2026-11-19 replaced: + (d)]
        for col, val in ((f"call_L_{tag}", cL), (f"call_gamma_{tag}", cG), (f"call_zdir_{tag}", cD), (f"call_zdir_cov_{tag}", cDc), (f"call_repairing_{tag}", cR)): T.loc[m, col] = val
        cnt = lambda c, v: int((c == v).sum())
        calls.append(dict(level=lv, set=s_, pairs=n, first_genes=int(T.x[m].nunique()), clones_both_times=M,
                          L_first=cnt(cL, "first leads"), L_target=cnt(cL, "target leads"), L_both=cnt(cL, "both"),
                          gamma_first=cnt(cG, "first leads"), gamma_target=cnt(cG, "target leads"),
                          zdir_first=cnt(cD, "first leads"), zdir_target=cnt(cD, "target leads"), zdir_both=cnt(cD, "both"),
                          zdir_cov_first=cnt(cDc, "first leads"), zdir_cov_target=cnt(cDc, "target leads"), pct_gamma_positive=100 * (gm > 0).mean(),
                          # [2026-11-19] (d) yscher's re-pairing test; x -> y and y -> x counted as yscher does (a pair passing both counts in both)
                          repairing_first=int(rf.sum()), repairing_target=int(rr.sum()), repairing_both=cnt(cR, "both"), draws=DRAWS))
Sm = pd.DataFrame(calls); Sm.to_csv(f"{OUT}/summary.csv", index=False); pd.DataFrame(funnel).to_csv(f"{OUT}/funnel.csv", index=False)
T.to_csv(f"{OUT}/tested_pairs.csv.gz", index=False, compression="gzip")
cc = [c for c in T.columns if c.startswith("call_")]
G = T.groupby(["set", "x"], sort=False).agg(replaces_TF=("replaces_TF", "first"), pairs=("y", "size"), stage2_pairs=("stage2", "sum"),
                                          **{f"{c}_{w}": (c, (lambda v, w=w: int((v == w).sum()))) for c in cc for w in ("first leads", "target leads")}).reset_index()
G.to_csv(f"{OUT}/by_gene.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(Sm.round(1).to_string(index=False))
print(MT[["scheme", "TF", "standin", "TF_h0", "standin_h0", "TF_change", "standin_change"]].round(2).to_string(index=False))
print(f"z_dir with vs without covariance: max |diff| fw {np.nanmax(np.abs(T.z_dir_fw - T.z_dir_fw_cov)):.3f}, rv {np.nanmax(np.abs(T.z_dir_rv - T.z_dir_rv_cov)):.3f}"); P("done")
