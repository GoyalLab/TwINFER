#!/usr/bin/env python3
"""Inputs for GRNBoost2, GENIE3 and SCODE on the genes TwINFER tested in the endo2 direction pipeline (direction_pipeline_endo2.py). NOT FINAL.
Genes : every gene of direction_pipeline/{nochip,relevant}/tested_pairs.csv.gz (TFs, targets, stand-ins; Stage I at 15 h, both heritable at 0 h).
Cells : the same cells as TwINFER: yscher's singletCode calls (min 4 UMI, dominance 50, diff 0), clone-labelled QC cells, no size cap.
Values: log1p(CP10k) (CP10k over all genes of the cell).
Runs  : T0 = 0 h cells, T15 = 15 h cells, ALL = both pooled.
Time for SCODE: (1) diffusion pseudotime: scanpy DPT on the stored endo2 PCA (5k HVG, 50 PCs) of the labelled cells of both times (15 neighbours),
        root = the 0 h cell with the highest POU5F1; SCODE gets the DPT ranks of the run's cells / number of cells
        (47 outlier cells with DPT > 0.3, max 1.0, would otherwise set the time scale). (2) real time (ALL only): 0 h = 0, 15 h = 15.
usage: other_methods_prepare_inputs.py
Output: analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline/other_methods/inputs/{genes.txt, expr_<run>.npz (cells x genes, float32),
        scode_<run>_<time>/{expr.tsv (genes x cells, no header), time.tsv (cell, time)}, cells.csv (cell, timepoint, clone, dpt)}
"""
import os
import anndata as ad, h5py, numpy as np, pandas as pd, scanpy as sc
# R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; B = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024"; OUT = f"{B}/direction_pipeline/other_methods/inputs"; os.makedirs(OUT, exist_ok=True)   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; B = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024"; NB = f"{R}/analysis_data/hpsc_cross_correlation"; OUT = f"{NB}/other_methods/inputs"; os.makedirs(OUT, exist_ok=True)
H = f"{R}/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes_barcodes2runs.h5ad"
YS = "/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/twinfer_2way_endo/merged_sidereaction/singletcode_sweep/min4_dom50_diff0/clone_labels_union_umis.csv"   # read only
# G = sorted(set().union(*[set(t.x) | set(t.y) for t in (pd.read_csv(f"{B}/direction_pipeline/{k}/tested_pairs.csv.gz") for k in ("nochip", "relevant"))]))   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
# G = sorted(set().union(*[set(t.x) | set(t.y) for t in (pd.read_csv(f"{NB}/{k}_allstandins_repairing/tested_pairs.csv.gz") for k in ("nochip", "relevant", "anycell"))]))   # all three lists (anycell was missing before)   # [2026-11-19 replaced: user: all TFs, all Stage I pairs -> every gene of the pipeline's universe]
# G = sorted(set(G) | {"POU5F1"}); open(f"{OUT}/genes.txt", "w").write("\n".join(G) + "\n"); print("genes", len(G))
# [2026-11-19] genes = the universe of direction_pipeline_endo2.py: genes detected (> 0) in >= 5 % of the clone-labelled cells at 0 h AND at 15 h that are
# Lambert TFs or non-TF genes not on exclusion list B. Every Stage I pair and every stand-in of every list comes from this set, so one run per method scores
# both the h-filtered pairs and all Stage I pairs. genes_hfiltered.txt = genes of the h-filtered tested pairs (<list>_allstandins_repairing), for GENIE3.
import json
LAMBERT = {l.strip().upper() for l in open("/gpfs/projects/b1255/yscher/Transcriptomic Distance/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}   # read only
EXCL = set(json.load(open(f"{R}/final_figure_data/real_data_analysis_and_melanoma/input_folder/exclusion_list_B.json"))["_union_all"])
with h5py.File(H, "r") as f:
    genes_ = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr_ = f["X/indptr"][:]; tp_ = ad.io.read_elem(f["obs"]).timepoint.astype(str).to_numpy()
    lab_ = pd.read_csv(YS, keep_default_na=False).clone_by_singlet_category.to_numpy(); det_ = {}
    for t in ("T0", "T15"):
        rr = np.flatnonzero((tp_ == t) & (lab_ != "")); cnt = np.zeros(len(genes_))
        for r in rr: cnt[f["X/indices"][ptr_[r]:ptr_[r + 1]]] += 1
        det_[t] = cnt / len(rr)
ok_ = (det_["T0"] >= .05) & (det_["T15"] >= .05); tf_ = pd.Index(genes_).str.upper().isin(LAMBERT)
G = sorted(set(genes_[ok_ & tf_]) | set(genes_[ok_ & ~tf_ & ~pd.Index(genes_).isin(EXCL)]))
G = sorted(set(G) | {"POU5F1"}); open(f"{OUT}/genes.txt", "w").write("\n".join(G) + "\n"); print("genes (universe)", len(G), "TFs", int(pd.Index(G).str.upper().isin(LAMBERT).sum()))
HF = [f"{NB}/{k}_allstandins_repairing/tested_pairs.csv.gz" for k in ("nochip", "relevant", "anycell")]
if all(os.path.exists(h) for h in HF):
    GH = sorted(set().union(*[set(t.x) | set(t.y) for t in (pd.read_csv(h, usecols=["x", "y"]) for h in HF)]) | {"POU5F1"}); assert set(GH) <= set(G)
    open(f"{OUT}/genes_hfiltered.txt", "w").write("\n".join(GH) + "\n"); print("genes of the h-filtered tested pairs", len(GH))
else: print("h-filtered runs not finished: genes_hfiltered.txt not written")
with h5py.File(H, "r") as f:
    obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
    CLy = pd.read_csv(YS, keep_default_na=False); assert (CLy.cell.values == obs.index.astype(str).values).all()
    rows = np.flatnonzero(CLy.clone_by_singlet_category.values != ""); gpos = pd.Series(np.arange(len(genes)), index=genes); rem = -np.ones(len(genes), int); rem[gpos[G].values] = np.arange(len(G))
    Xl = np.zeros((len(rows), len(G)), np.float32)
    for k, r in enumerate(rows):
        a, b = ptr[r], ptr[r + 1]; J = f["X/indices"][a:b]; V = f["X/data"][a:b].astype(float); m = rem[J] >= 0; Xl[k, rem[J[m]]] = np.log1p(V[m] / V.sum() * 1e4)
cells = pd.DataFrame({"cell": obs.index.astype(str)[rows], "timepoint": obs.timepoint.astype(str).values[rows], "clone": CLy.clone_by_singlet_category.values[rows]})
z = np.load(f"{B}/endo2_pca5k.npz", allow_pickle=True); assert (obs.index.astype(str) == z["cells"].astype(str)).all()
A = ad.AnnData(X=np.zeros((len(rows), 1), np.float32)); A.obsm["X_pca"] = z["pca"][rows].astype(np.float32)
sc.pp.neighbors(A, n_neighbors=15, use_rep="X_pca", random_state=0); sc.tl.diffmap(A, random_state=0)
t0 = np.flatnonzero(cells.timepoint.values == "T0"); A.uns["iroot"] = int(t0[np.argmax(Xl[t0, G.index("POU5F1")])]); sc.tl.dpt(A)
cells["dpt"] = A.obs.dpt_pseudotime.values; cells.to_csv(f"{OUT}/cells.csv", index=False)
print(cells.groupby("timepoint").dpt.describe().round(3).to_string()); print("finite dpt:", np.isfinite(cells.dpt).mean())
RUNS = {"T0": cells.timepoint.values == "T0", "T15": cells.timepoint.values == "T15", "ALL": np.ones(len(cells), bool)}
for run, m in RUNS.items():
    np.savez_compressed(f"{OUT}/expr_{run}.npz", X=Xl[m], genes=np.array(G), cells=cells.cell.values[m])
    times = {"dpt": pd.Series(cells.dpt.values[m]).rank().values / m.sum()} | ({"realtime": np.where(cells.timepoint.values[m] == "T0", 0., 15.)} if run == "ALL" else {})
    for tn, tv in times.items():
        d = f"{OUT}/scode_{run}_{tn}"; os.makedirs(d, exist_ok=True); ok = np.isfinite(tv)
        pd.DataFrame(Xl[m][ok].T).to_csv(f"{d}/expr.tsv", sep="\t", header=False, index=False)
        pd.DataFrame({"cell": cells.cell.values[m][ok], "t": tv[ok]}).to_csv(f"{d}/time.tsv", sep="\t", header=False, index=False)
        print(run, tn, "cells", int(ok.sum()))

# [2026-11-19 added] branch-split pseudotime for SCODE (user: test both, single DPT and per branch, as BEELINE does for branching data)
# Leiden (resolution 0.3, igraph, seed 0) on the same 15-neighbour graph: 0 = pluripotent start (POU5F1), 2 = 15 h cells not yet differentiated,
# 3 = endoderm (SOX17, GATA6), 1 = mesoderm-like (HAND1, MESP1, LHX1), 4 = outlier island (38 cells, dropped). Cluster roles are checked by marker means below.
# Branch 'endo' = clusters 0, 2, 3; branch 'meso' = clusters 0, 2, 1. DPT recomputed on each branch's cells (own 15-neighbour graph), same root cell;
# SCODE gets the DPT ranks of the run's cells / number of cells. Runs T0, T15, ALL per branch.
sc.tl.leiden(A, resolution=0.3, random_state=0, key_added="leiden", flavor="igraph", n_iterations=2, directed=False); cells["leiden"] = A.obs.leiden.astype(int).values
mk = pd.DataFrame({g: Xl[:, G.index(g)] for g in ("POU5F1", "SOX17", "GATA6", "HAND1", "MESP1") if g in G}).assign(cl=cells.leiden.values, t15=cells.timepoint.values == "T15")
tab = mk.groupby("cl").mean(); tab["n"] = mk.groupby("cl").size(); print(tab.round(2).to_string())
role = {"endo": int(tab.SOX17.idxmax()), "meso": int(tab.HAND1.idxmax()), "island": int(tab.n.idxmin())}
start = [k for k in tab.index if k not in role.values()]; assert len(start) == 2 and len(tab) == 5, "cluster roles changed - check the table"
print("roles", role, "shared start clusters", start)
for br in ("endo", "meso"):
    keep = cells.leiden.isin(start + [role[br]]).values; Ab = ad.AnnData(X=np.zeros((keep.sum(), 1), np.float32)); Ab.obsm["X_pca"] = A.obsm["X_pca"][keep]
    sc.pp.neighbors(Ab, n_neighbors=15, use_rep="X_pca", random_state=0); sc.tl.diffmap(Ab, random_state=0)
    Ab.uns["iroot"] = int(np.flatnonzero(keep).tolist().index(A.uns["iroot"])); sc.tl.dpt(Ab)
    cells[f"dpt_{br}"] = np.nan; cells.loc[keep, f"dpt_{br}"] = Ab.obs.dpt_pseudotime.values
    for run, m in RUNS.items():
        mm = m & keep & np.isfinite(cells[f"dpt_{br}"].values); tv = pd.Series(cells[f"dpt_{br}"].values[mm]).rank().values / mm.sum()
        d = f"{OUT}/scode_{run}_dpt{br}"; os.makedirs(d, exist_ok=True)
        pd.DataFrame(Xl[mm].T).to_csv(f"{d}/expr.tsv", sep="\t", header=False, index=False)
        pd.DataFrame({"cell": cells.cell.values[mm], "t": tv}).to_csv(f"{d}/time.tsv", sep="\t", header=False, index=False); print(run, br, "cells", int(mm.sum()))
cells.to_csv(f"{OUT}/cells.csv", index=False)
