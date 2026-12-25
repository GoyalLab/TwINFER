#!/usr/bin/env python3
"""PCA of all cells, and diffusion pseudotime of the cells with a clone label (time axis of SCODE; the PCA is also used by the PCA distance figure).

PCA      : all cells of both time points: counts -> 10,000 per cell -> log1p -> 5,000 highly variable genes (seurat) -> scale (max 10) -> 50 components (arpack, seed 0).
DPT      : cells with a clone label, 15 neighbours on the 50 components, diffusion map, root = the 0 h cell with the highest log1p CP10k of POU5F1.
Inputs   : h5ad, preprocessing/clone_labels.csv.
Outputs  : analysis_data/inference/pca_50.npz (pca: cells x 50, variance_ratio, cells), analysis_data/inference/pseudotime.csv (cell, timepoint, dpt)
Usage    : python pseudotime.py      Runtime: about 20 minutes, up to 32 GB."""
# %% Imports
import anndata as ad, h5py, numpy as np, pandas as pd, scanpy as sc
from common import OUT, PRE, pre

# %% Settings
ROOT_GENE = "POU5F1"

# %% Main
if __name__ == "__main__":
    a = ad.read_h5ad(pre.path("h5ad"))
    table = pd.read_csv(PRE / "clone_labels.csv", keep_default_na=False); assert (table.cell.values == a.obs_names.astype(str)).all()
    a.X = a.X.astype(np.float32); a.var_names_make_unique()
    b = ad.AnnData(a.X.copy(), obs=a.obs[[]].copy(), var=a.var[[]].copy())
    sc.pp.filter_genes(b, min_cells=1); sc.pp.normalize_total(b, target_sum=1e4); sc.pp.log1p(b)
    root_value = np.asarray(b[:, ROOT_GENE].X.todense()).ravel()
    sc.pp.highly_variable_genes(b, n_top_genes=5000, flavor="seurat")
    h = b[:, b.var["highly_variable"]].copy(); sc.pp.scale(h, max_value=10)
    sc.tl.pca(h, n_comps=50, svd_solver="arpack", random_state=0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pca_50.npz", pca=h.obsm["X_pca"].astype(np.float32), variance_ratio=h.uns["pca"]["variance_ratio"], cells=np.array(table.cell.values, dtype=str))
    rows = np.flatnonzero(table.clone.values != "")
    n = ad.AnnData(X=np.zeros((len(rows), 1), np.float32)); n.obsm["X_pca"] = h.obsm["X_pca"][rows].astype(np.float32)
    sc.pp.neighbors(n, n_neighbors=15, use_rep="X_pca", random_state=0); sc.tl.diffmap(n, random_state=0)
    timepoint = table.timepoint.values[rows]; t0 = np.flatnonzero(timepoint == "T0")
    n.uns["iroot"] = int(t0[np.argmax(root_value[rows][t0])]); sc.tl.dpt(n)
    out = pd.DataFrame({"cell": table.cell.values[rows], "timepoint": timepoint, "dpt": n.obs.dpt_pseudotime.values})
    OUT.mkdir(parents=True, exist_ok=True); out.to_csv(OUT / "pseudotime.csv", index=False)
    print(out.groupby("timepoint").dpt.describe().round(3).to_string())
