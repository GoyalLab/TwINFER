#!/usr/bin/env python3
"""Random (unmatched) stand-ins for the no-h relevant TF set: TwINFER L rule (10 draws) and GRNBoost2 (100 draws). NOT FINAL. [2026-11-22, user]
User: "for stand-in, can we pick same number of genes as the TF with its target - can you do such 10 resampling. for twinfer use L and for grnboost, do 100
      resampling maybe? no need to match anything"; choices: no-h TF pairs, any gene; "choose random after filtering and one more set with random";
      GRNBoost2 = 100 random stand-in draws scored on the existing all-gene fit.
TF set : relevant_allstandins_repairing_noh TF with its target (Stage I at 15 h, no h filter): 19,898 pairs, 86 TFs.
Pool   : the pipeline's stand-in pool = non-TF targets (detected >= 5 % at 0 h and 15 h, not on exclusion list B) minus MT-, MALAT1, XACT, NEAT1, XIST, TSIX,
         RPL23AP7. No matching on anything. Each draw: one random pool gene per TF (each gene once per draw, never one of that TF's own targets).
Sets   : 'random, Stage I-filtered' : the random gene g of TF t (k_t Stage I pairs) is drawn among pool genes with >= k_t Stage I pairs to any target
                                      (|z_rho at 15 h| >= z*, z* = the smallest |z_rho_15h| of the TF set = the TF set's BH cut), then k_t of g's Stage I
                                      pairs at random -> same number of regulators and pairs as the TF set, all correlated like the TF pairs; targets differ.
         'random, unfiltered'       : g against t's own Stage I targets, every pair tested (no correlation filter) -> same regulators / pairs / targets.
TwINFER: rule (a) L of direction_pipeline_endo2.py: L(x -> y) = rho_dag(x -> y) - k rho_dag(y -> y), k = C_0h / h_y,0h if y heritable at 0 h else 0;
         z = sign(rho_15h) L sqrt(m - 1), p = 2 P(Z > |z|), BH per set over both directions, q <= 0.05, 'x leads' = x -> y passes with z > 0 and y -> x does not.
         rho_dag = mean over the m cross clones of z(x, 0 h) z'(y, 15 h) (the pipeline's re-pairing z form; asserted equal to its weighted-pair form there).
         Check: the TF set's L_fw / L_rv / z_L and call_L_stage1 must reproduce tested_pairs.csv.gz.
GRNBoost2: share score s(x -> y) = I(x -> y) / sum_reg I(. -> y) of other_methods/grnboost2/importance_ALL.npz (all 8,676 genes, pooled cells, one fit);
         % first larger among pairs with d = s(x -> y) - s(y -> x) != 0. Draws 0-9 are the TwINFER draws.
Output : analysis_data/hpsc_cross_correlation/relevant_noh_random_standins[_test]/{draws.csv, pairs_draw<d>.csv.gz (TwINFER draws), standins.csv, settings.json}
env    : TEST=1 (300 pool genes, 2 TwINFER + 3 GRNBoost2 draws), NTW (TwINFER draws, 10), NGB (GRNBoost2 draws, 100), OUTSUFFIX (appended to the folder name)
HMATCH=1 [2026-11-22, user: "yes, h-matched redraw for both"] -> relevant_noh_random_standins_hmatched[_test]/. Reason: 35 of the TF set's 36 L 'first' calls
         have a heritable TF and the GRNBoost2 lean follows h (heritable TF -> non-heritable target 97 % first, the reverse 15 %), while ~5 % of random genes
         are heritable. Regulator matched on 'heritable at 0 h' (the 414): heritable TF -> heritable pool gene, else non-heritable. Stage I-filtered set: also
         the number of heritable targets of TF t is matched (n_h of g's Stage I pairs from heritable targets, k_t - n_h from non-heritable; if no gene has
         enough of both, the gene with the smallest shortfall, filled from the other class; shortfall recorded). Unfiltered set: targets = the TF's own (matched).
         GRNBoost2 % first is also written per (regulator heritable, target heritable) cell.
"""
import json, os, sys, time
import anndata as ad, h5py, numpy as np, pandas as pd
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import clone_twin_stats_matrix, benjamini_hochberg, weighted_ranks

TEST = os.environ.get("TEST") == "1"; NTW, NGB = (2, 3) if TEST else (int(os.environ.get("NTW", "10")), int(os.environ.get("NGB", "100")))
FDR, DET = .05, .05; t00 = time.time(); P = lambda *a: print(f"[{time.time() - t00:.0f}s]", *a, flush=True)
HM = os.environ.get("HMATCH") == "1"
# N = f"{R}/analysis_data/hpsc_cross_correlation"; OUT = f"{N}/relevant_noh_random_standins{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-22 HMATCH folder]
# N = f"{R}/analysis_data/hpsc_cross_correlation"; OUT = f"{N}/relevant_noh_random_standins{'_hmatched' if HM else ''}{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-22 OUTSUFFIX]
# [2026-11-22, user: 100 TwINFER draws] OUTSUFFIX (e.g. _ntw100) -> new folder; same seed, so draws 0-9 equal the NTW=10 run
N = f"{R}/analysis_data/hpsc_cross_correlation"; OUT = f"{N}/relevant_noh_random_standins{'_hmatched' if HM else ''}{os.environ.get('OUTSUFFIX', '')}{'_test' if TEST else ''}"; os.makedirs(OUT, exist_ok=True)
H = f"{R}/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes_barcodes2runs.h5ad"
YS = "/gpfs/projects/b1255/yscher/Transcriptomic Distance"   # read only
LAMBERT = {l.strip().upper() for l in open(f"{YS}/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}
EXCL = set(json.load(open(f"{R}/final_figure_data/real_data_analysis_and_melanoma/input_folder/exclusion_list_B.json"))["_union_all"])
STANDIN_EXCL = lambda g: g.startswith("MT-") or g in ("MALAT1", "XACT", "NEAT1", "XIST", "TSIX", "RPL23AP7")
ALIAS = {"C": "rho_s"}


def stats(Xm, Ym, clone, keys, **kw):   # as direction_pipeline_endo2.py
    try: return clone_twin_stats_matrix(Xm, Ym, clone, keys=keys, **kw)
    except KeyError:
        out = clone_twin_stats_matrix(Xm, Ym, clone, keys=[ALIAS.get(k, k) for k in keys], **kw); return {k: out[ALIAS.get(k, k)] for k in keys}


# 1. data exactly as the pipeline --------------------------------------------------------------------------------------------
with h5py.File(H, "r") as f:
    obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
    CLy = pd.read_csv(f"{YS}/exports/twinfer_2way_endo/merged_sidereaction/singletcode_sweep/min4_dom50_diff0/clone_labels_union_umis.csv", keep_default_na=False)
    assert (CLy.cell.values == obs.index.astype(str).values).all()
    lab, tp = CLy.clone_by_singlet_category.to_numpy(), obs.timepoint.astype(str).to_numpy()
    ROWS = {t: np.flatnonzero((tp == t) & (lab != "")) for t in ("T0", "T15")}; CL = {t: lab[ROWS[t]] for t in ROWS}; det = {}
    for t, rr in ROWS.items():
        cnt = np.zeros(len(genes))
        for r in rr: cnt[f["X/indices"][ptr[r]:ptr[r + 1]]] += 1
        det[t] = pd.Series(cnt / len(rr), index=genes)
    ok = (det["T0"] >= DET) & (det["T15"] >= DET); isTF = pd.Series(pd.Index(genes).str.upper().isin(LAMBERT), index=genes)
    tgts = np.array(sorted(genes[ok.values & ~isTF.values & ~pd.Index(genes).isin(EXCL)]))
    use = np.array(sorted(set(genes[ok.values]))); gpos = pd.Series(np.arange(len(genes)), index=genes); rem = -np.ones(len(genes), int); rem[gpos[use].values] = np.arange(len(use)); X = {}
    for t, rr in ROWS.items():
        Xt = np.zeros((len(rr), len(use)), np.float32)
        for k, r in enumerate(rr):
            a, b = ptr[r], ptr[r + 1]; J = f["X/indices"][a:b]; V = f["X/data"][a:b].astype(float); m = rem[J] >= 0; Xt[k, rem[J[m]]] = V[m] / V.sum() * 1e4
        X[t] = Xt
uix = pd.Series(np.arange(len(use)), index=use); sh = np.intersect1d(CL["T0"], CL["T15"]); M = len(sh); P("cells", {t: len(v) for t, v in CL.items()}, "m", M, "genes", len(use))
hh = {}
for t in ("T0",):
    hv = np.zeros(len(use))
    for a in range(0, len(use), 1000): hv[a:a + 1000] = clone_twin_stats_matrix(X[t][:, a:a + 1000].astype(float), X[t][:, :1].astype(float), CL[t], keys=["h_x"])["h_x"].ravel()
    hh[t] = pd.Series(hv, index=use)
v = pd.Series(CL["T0"]).value_counts(); n2 = v[v >= 2].to_numpy(float); sxx = np.sqrt((1 / (n2 * (n2 - 1) / 2)).sum()) / len(n2)
her = set(use[benjamini_hochberg(norm.sf(hh["T0"].values / sxx)) <= FDR]); P("heritable at 0 h", len(her)); assert len(her) == 414

# 2. clone-level z (0 h) and z' (15 h) for every gene: the pipeline's std_(XA), std_(XB) without building the cross pairs ------
# clone mean over the clone's cross cell pairs (weight 1 / (n0 n15), normalised in the clone) = mean over the clone's cells at that time
Zt = {}
for t in ("T0", "T15"):
    w = 1 / pd.Series(CL[t]).map(pd.Series(CL[t]).value_counts()).values; ci = pd.Series(np.arange(M), index=sh).reindex(CL[t]).values; keep = ~np.isnan(ci); ci = ci[keep].astype(int)
    G = np.zeros((M, keep.sum())); G[ci, np.arange(keep.sum())] = 1; G /= G.sum(1, keepdims=True); m1, m2 = np.empty((M, len(use))), np.empty((M, len(use)))
    for q in range(len(use)):
        rk = weighted_ranks(X[t][:, q].astype(float), w).astype(np.float32).astype(float)[keep]; m1[:, q], m2[:, q] = G @ rk, G @ (rk * rk)
    Zt[t] = (m1 - m1.mean(0)) / np.sqrt(m2.mean(0) - m1.mean(0) ** 2)
Z0, Z1 = Zt["T0"], Zt["T15"]; P("clone z done")

# 3. TF set and checks -------------------------------------------------------------------------------------------------------
TP = pd.read_csv(f"{N}/relevant_allstandins_repairing_noh/tested_pairs.csv.gz", usecols=["set", "x", "y", "rho_15h", "z_rho_15h", "C_0h", "h0_y", "h0_x", "rho_dag_fw", "rho_dag_rv",
                                                                                         "L_fw", "L_rv", "z_L_fw", "z_L_rv", "call_L_stage1", "heritable_x", "heritable_y", "self_y"])
TF = TP[TP.set == "TF with its target"].reset_index(drop=True); zstar = TF.z_rho_15h.abs().min(); KT = TF.groupby("x").size().sort_values(ascending=False)
P("TF set", len(TF), "pairs", len(KT), "TFs; z* =", round(zstar, 4))
pool = np.array([g for g in tgts if not STANDIN_EXCL(g)]); rng = np.random.default_rng(20261122)
# if TEST: pool = rng.choice(pool, 300, replace=False); KT = (KT // 10).clip(lower=1)   # test: small pool, 1/10 of the pairs per TF   # [2026-11-22 HMATCH: test pool needs heritable genes]
if TEST and not HM: pool = rng.choice(pool, 300, replace=False)
if TEST and HM: ph_ = np.isin(pool, list(her)); pool = np.r_[rng.choice(pool[ph_], 40, replace=False), rng.choice(pool[~ph_], 260, replace=False)]   # test: 40 heritable + 260 others
if TEST: KT = (KT // 10).clip(lower=1)   # test: 1/10 of the pairs per TF
own = TF.groupby("x").y.apply(set).to_dict()


def L_calls(D):
    """rule (a) L for pairs D (x, y, rho_15h): returns D with L columns and call_L (BH over both directions of D)."""
    xi, yi = uix[D.x].values, uix[D.y].values; xa, ya = np.unique(xi), np.unique(yi); px, py = pd.Series(np.arange(len(xa)), index=xa)[xi].values, pd.Series(np.arange(len(ya)), index=ya)[yi].values
    C0 = np.empty(len(D))
    for a in range(0, len(xa), 200):
        mm = (px >= a) & (px < a + 200); C0[mm] = stats(X["T0"][:, xa[a:a + 200]].astype(float), X["T0"][:, ya].astype(float), CL["T0"], ["C"])["C"][px[mm] - a, py[mm]]
    D = D.assign(C_0h=C0, h0_x=hh["T0"][D.x].values, h0_y=hh["T0"][D.y].values, heritable_x=D.x.isin(her).values, heritable_y=D.y.isin(her).values)
    D["rho_dag_fw"], D["rho_dag_rv"] = (Z0[:, xi] * Z1[:, yi]).mean(0), (Z0[:, yi] * Z1[:, xi]).mean(0); D["self_y"], D["self_x"] = (Z0[:, yi] * Z1[:, yi]).mean(0), (Z0[:, xi] * Z1[:, xi]).mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        D["k_L_fw"] = np.where(D.heritable_y, D.C_0h / D.h0_y, 0.); D["k_L_rv"] = np.where(D.heritable_x, D.C_0h / D.h0_x, 0.)
    D["L_fw"], D["L_rv"] = D.rho_dag_fw - D.k_L_fw * D.self_y, D.rho_dag_rv - D.k_L_rv * D.self_x; sq = np.sqrt(M - 1)
    D["z_L_fw"], D["z_L_rv"] = np.sign(D.rho_15h) * D.L_fw * sq, np.sign(D.rho_15h) * D.L_rv * sq; n = len(D); zf, zr = D.z_L_fw.values, D.z_L_rv.values
    q = benjamini_hochberg(np.nan_to_num(2 * norm.sf(np.abs(np.r_[zf, zr])), nan=1)); pf, pr = (q[:n] <= FDR) & (zf > 0), (q[n:] <= FDR) & (zr > 0)
    D["call_L"] = np.select([pf & ~pr, pr & ~pf, pf & pr], ["first leads", "target leads", "both"], "none"); return D


if True:   # reproduce the pipeline's L on the TF set (also in TEST)
    Q = L_calls(TF[["x", "y", "rho_15h"]].copy())
    for c in ("C_0h", "rho_dag_fw", "rho_dag_rv", "self_y", "L_fw", "L_rv", "z_L_fw", "z_L_rv"): d_ = np.nanmax(np.abs(Q[c] - TF[c])); P(f"check {c}: max |diff| {d_:.2e}"); assert d_ < 1e-5, c
    assert (Q.call_L.values == TF.call_L_stage1.values).all(), "call_L differs"; P("check call_L identical:", Q.call_L.value_counts().to_dict())

# 4. Stage I statistics of every pool gene against every target at 15 h ------------------------------------------------------
yi_all = uix[tgts].values; RHO = np.empty((len(pool), len(tgts)), np.float32); ZR = np.empty_like(RHO)
for a in range(0, len(pool), 25):
    S = clone_twin_stats_matrix(X["T15"][:, uix[pool[a:a + 25]].values].astype(float), X["T15"][:, yi_all].astype(float), CL["T15"], chunk_y=1000, keys=["rho", "z_rho"])
    RHO[a:a + 25], ZR[a:a + 25] = S["rho"], S["z_rho"]
    if a % 1000 == 0: P(f"  Stage I matrix {a}/{len(pool)}")
tpos = pd.Series(np.arange(len(tgts)), index=tgts); ppos = pd.Series(np.arange(len(pool)), index=pool)
for i, g in enumerate(pool):
    if g in tpos.index: ZR[i, tpos[g]] = 0   # no self pair
PASS = np.abs(ZR) >= zstar; NPASS = PASS.sum(1); P("Stage I matrix done; pool genes", len(pool), "median Stage I pairs per gene", int(np.median(NPASS)), "max", int(NPASS.max()))
PH = np.isin(pool, list(her)); TH = np.isin(tgts, list(her)); NPH, NPN = (PASS & TH).sum(1), (PASS & ~TH).sum(1)   # [HMATCH] heritable pool genes / targets
TFH = {t: t in her for t in KT.index}; NHT = TF.assign(yh=TF.y.isin(her)).groupby("x").yh.sum().reindex(KT.index).astype(int).to_dict()
if TEST: NHT = {t: min(NHT[t], KT[t]) for t in KT.index}
P("[HMATCH]" if HM else "[info]", "heritable pool genes", int(PH.sum()), "of", len(pool), "; heritable TFs", sum(TFH.values()), "of", len(TFH),
  "; heritable targets among TF pairs", int(TF.y.isin(her).sum()), "of", len(TF))

# 5. draws -------------------------------------------------------------------------------------------------------------------
Z = np.load(f"{N}/other_methods/grnboost2/importance_ALL.npz", allow_pickle=True); GG = list(Z["genes"]); I = Z["importance"].astype(np.float64); tot = I.sum(0); tot[tot == 0] = 1
gi = pd.Series(np.arange(len(GG)), index=GG); del Z


def grn(D):
    ok_ = D.x.isin(gi.index) & D.y.isin(gi.index); ix, iy = gi[D.x[ok_]].values, gi[D.y[ok_]].values; d = I[ix, iy] / tot[iy] - I[iy, ix] / tot[ix]
    r = dict(grn_scored=int(ok_.sum()), grn_larger_first=int((d > 0).sum()), grn_larger_target=int((d < 0).sum()), grn_pct_first=100 * (d > 0).sum() / max((d != 0).sum(), 1))
    xh, yh = D.x[ok_].isin(her).values, D.y[ok_].isin(her).values   # [HMATCH] split by (regulator heritable, target heritable)
    for a in (1, 0):
        for b in (1, 0):
            m_ = (xh == a) & (yh == b); r[f"grn_first_x{a}y{b}"], r[f"grn_linked_x{a}y{b}"] = int((d[m_] > 0).sum()), int((d[m_] != 0).sum())
    return r


def summ(D, draw, label, tw):
    r = dict(draw=draw, set=label, pairs=len(D), regulators=D.x.nunique(), targets=D.y.nunique(), **grn(D))
    if tw: c = D.call_L; r.update(L_first=int((c == "first leads").sum()), L_target=int((c == "target leads").sum()), L_both=int((c == "both").sum()))
    return r


rows = [summ(Q, -1, "TF with its target", True)]; srows = []
for d in range(max(NTW, NGB)):
    used, A, Bp = set(), [], []
    for t, k in KT.items():
        bad = used | own.get(t, set()); short = 0
        if not HM:
            cand = [g for g in pool[NPASS >= k] if g not in bad]
            if not cand: cand = [pool[np.argmax(np.where([g in bad for g in pool], -1, NPASS))]]   # no gene with k Stage I pairs: the one with most
            g = cand[rng.integers(len(cand))]; used.add(g); i = ppos[g]; js = np.flatnonzero(PASS[i]); js = rng.choice(js, min(k, len(js)), replace=False)
        else:   # [HMATCH] same regulator h status, same number of heritable targets
            nh = NHT[t]; ok = (PH == TFH[t]) & ~np.isin(pool, list(bad)); sf = np.maximum(0, nh - NPH) + np.maximum(0, k - nh - NPN); sf = np.where(ok, sf, 10 ** 9)
            assert sf.min() < 10 ** 9, f"[HMATCH] no unused pool gene with the h status of {t}"
            ci = np.flatnonzero(sf == sf.min()); i = ci[rng.integers(len(ci))]; g = pool[i]; used.add(g); short = int(sf[i])
            jh, jn = np.flatnonzero(PASS[i] & TH), np.flatnonzero(PASS[i] & ~TH); ah = min(nh, len(jh)); an = min(k - ah, len(jn)); ah = min(len(jh), k - an)   # fill shortfall from the other class
            js = np.r_[rng.choice(jh, ah, replace=False), rng.choice(jn, an, replace=False)].astype(int)
        A.append(pd.DataFrame({"x": g, "y": tgts[js], "rho_15h": RHO[i, js].astype(float), "replaces_TF": t}))
        bad = used | own.get(t, set())
        # cb = [x for x in pool if x not in bad]; h = cb[rng.integers(len(cb))]; used.add(h)   # [2026-11-22 HMATCH: same h status in HM mode]
        cb = [x for x, xh_ in zip(pool, PH) if x not in bad and (not HM or xh_ == TFH[t])]; assert cb, f"[HMATCH] no unused pool gene with the h status of {t}"
        h = cb[rng.integers(len(cb))]; used.add(h)
        ys = np.array(sorted(own[t] if not TEST else list(own[t])[:k])); ys = ys[ys != h]
        Bp.append(pd.DataFrame({"x": h, "y": ys, "rho_15h": RHO[ppos[h], tpos[ys].values].astype(float), "replaces_TF": t}))
        srows += [dict(draw=d, TF=t, k=k, TF_heritable=TFH[t], TF_heritable_targets=NHT[t], standin_filtered=g, filtered_heritable=bool(g in her),
                       filtered_pairs=len(js), filtered_heritable_targets=int(TH[js].sum()), shortfall=short, standin_unfiltered=h, unfiltered_heritable=bool(h in her))]
    A, Bp = pd.concat(A, ignore_index=True), pd.concat(Bp, ignore_index=True); tw = d < NTW
    if tw: A, Bp = L_calls(A), L_calls(Bp); pd.concat([A.assign(set="random, Stage I-filtered"), Bp.assign(set="random, unfiltered")]).to_csv(f"{OUT}/pairs_draw{d}.csv.gz", index=False, compression="gzip")
    rows += [summ(A, d, "random, Stage I-filtered", tw), summ(Bp, d, "random, unfiltered", tw)]
    if tw or d % 10 == 0: P(f"draw {d}:", rows[-2], rows[-1])
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/draws.csv", index=False); pd.DataFrame(srows).to_csv(f"{OUT}/standins.csv", index=False)
json.dump(dict(NTW=NTW, NGB=NGB, zstar=float(zstar), seed=20261122, pool=len(pool), test=TEST, hmatch=HM), open(f"{OUT}/settings.json", "w"), indent=1)
if HM:
    ST = pd.DataFrame(srows); P("[HMATCH] regulator h status matched:", bool((ST.filtered_heritable == ST.TF_heritable).all() and (ST.unfiltered_heritable == ST.TF_heritable).all()),
                                "; heritable-target count matched in", int((ST.filtered_heritable_targets == ST.TF_heritable_targets).sum()), "of", len(ST), "TF x draw; total shortfall", int(ST.shortfall.sum()))
    G4 = S.groupby("set", sort=False)[[c for c in S.columns if c.startswith("grn_first_x") or c.startswith("grn_linked_x")]].sum()   # pooled over draws
    for a in (1, 0):
        for b in (1, 0): G4[f"pct_x{a}y{b}"] = (100 * G4[f"grn_first_x{a}y{b}"] / G4[f"grn_linked_x{a}y{b}"].clip(lower=1)).round(1)
    print("GRNBoost2 % first per (regulator heritable x, target heritable y), pooled over draws:"); print(G4[[c for c in G4.columns if c.startswith("pct") or c.startswith("grn_linked")]].to_string())
pd.set_option("display.width", 250)
print(S.groupby("set").agg(draws=("draw", "size"), pairs=("pairs", "median"), regs=("regulators", "median"), L_first=("L_first", "median"), L_target=("L_target", "median"),
                           L_first_max=("L_first", "max"), grn_pct=("grn_pct_first", "median"), grn_lo=("grn_pct_first", lambda v: np.percentile(v, 2.5)),
                           grn_hi=("grn_pct_first", lambda v: np.percentile(v, 97.5))).round(1).to_string()); P("wrote", OUT)
