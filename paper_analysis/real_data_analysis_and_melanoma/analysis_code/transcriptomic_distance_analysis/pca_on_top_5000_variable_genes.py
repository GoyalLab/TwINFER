#!/usr/bin/env python3
"""PCA on the top 5,000 highly variable genes for every final dataset + elbow plots.

usage  : pca_on_top_5000_variable_genes.py [--no-combine] <dataset> [<dataset> ...]      (names: LOADERS in load_final_datasets.py), or: combine
Steps  : counts -> normalize_total(1e4) -> log1p -> top 5,000 highly variable genes (flavor "seurat", no batch key) -> scale(max_value=10)
         -> PCA (50 PCs, arpack, random_state 0). SpaceBar (small targeted gene panel): PCA on the counts of all genes. CellTag: values are already log1p CP10k.
Output : analysis_data/transcriptomic_distance_analysis/pca5k/<dataset>_pca5k.npz (PCs, variance, genes, cell ids), summary_<dataset>.json, elbow_<dataset>.png
Paths  : TWINFER_PROJECT_ROOT (required); QCV_FIN / QCV_OUT: other input / output folder.
"""
# %% Imports
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_final_datasets import LOADERS, OUT, final_counts

# %% Settings
PCA_DIR = f"{OUT}/pca5k"
N_HVG, N_PC = 5000, 50


# %% Functions
def elbow(vr):
    """kneedle-style: PC with the largest distance below the chord of the variance-ratio curve."""
    y = np.log(vr)
    x = np.arange(len(y))
    chord = y[0] + (y[-1] - y[0]) * x / (len(y) - 1)
    return int(np.argmax(chord - y)) + 1


def run(name):
    """PCA on the top 5,000 highly variable genes of one dataset (raw counts as is for SpaceBar) with the elbow PC; writes the PCs and a summary json."""
    os.makedirs(PCA_DIR, exist_ok=True)
    X, cells, genes, obs = final_counts(name)
    X, sample, note = X.astype(np.float32), obs["sample"].astype(str).to_numpy(), "final counts"
    n, g = X.shape
    a = sc.AnnData(X)
    a.var_names = pd.Index(genes).astype(str)
    a.var_names_make_unique()
    a.obs_names = pd.Index(cells).astype(str)
    if name == "melanoma_xenograft_SpaceBar":
        # smFISH-like targeted panel: raw numbers as is - no gene filter, no normalization, no log1p, no HVG selection, no scaling; PCA on all panel genes
        note += "; raw counts as is (smFISH-like): no normalization, log1p, HVG selection or scaling; PCA on all panel genes"
        hv = a.var_names.to_list()
        b = a
    else:
        sc.pp.filter_genes(a, min_cells=1)
        d = a.X.data[: min(len(a.X.data), 5_000_000)]
        if np.allclose(d, np.round(d)):
            sc.pp.normalize_total(a, target_sum=1e4)
            sc.pp.log1p(a)
        else:  # the available matrix is already normalized (e.g. CellTag): use as is
            note += "; X is NOT integer counts -> used as stored (no normalize/log1p)"
        sc.pp.highly_variable_genes(a, n_top_genes=min(N_HVG, a.n_vars - 1), flavor="seurat")
        hv = a.var_names[a.var["highly_variable"]].to_list()
        b = a[:, hv].copy()
        sc.pp.scale(b, max_value=10)
    sc.tl.pca(b, n_comps=N_PC, svd_solver="arpack", random_state=0)
    vr = b.uns["pca"]["variance_ratio"]
    var = b.uns["pca"]["variance"]
    tmp = f"{PCA_DIR}/.{name}_pca5k.tmp.npz"        # atomic: readers never see a half-written file
    np.savez_compressed(tmp, pca=b.obsm["X_pca"].astype(np.float32), variance=var,
                        variance_ratio=vr, hvg=np.array(hv), cells=np.array(cells), sample=np.array(sample))
    os.replace(tmp, f"{PCA_DIR}/{name}_pca5k.npz")
    e = elbow(vr)
    info = dict(dataset=name, n_cells=int(n), n_genes_total=int(g), n_genes_expressed=int(a.n_vars), n_hvg=len(hv),
                source=note, elbow_pc=e, pc1_ratio=float(vr[0]), cum_var_at_elbow=float(vr[:e].sum()),
                cum_var_50=float(vr.sum()), pcs_to_50pct_of_top50=int(np.searchsorted(np.cumsum(vr) / vr.sum(), 0.5) + 1))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(np.arange(1, N_PC + 1), vr * 100, "o-", ms=3)
    ax[0].axvline(e, color="r", ls="--", lw=1, label=f"elbow ~ PC{e}")
    ax[0].set_xlabel("PC"); ax[0].set_ylabel("% variance explained (of scaled 5k-HVG matrix)"); ax[0].legend()
    ax[1].plot(np.arange(1, N_PC + 1), np.cumsum(vr) * 100, "o-", ms=3)
    ax[1].set_xlabel("PC"); ax[1].set_ylabel("cumulative % variance")
    fig.suptitle(f"{name}: PCA on top {len(hv)} HVGs, {n} cells ({note})", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{PCA_DIR}/elbow_{name}.png", dpi=110); plt.close(fig)
    json.dump(info, open(f"{PCA_DIR}/.summary_{name}.tmp", "w"), indent=1)
    os.replace(f"{PCA_DIR}/.summary_{name}.tmp", f"{PCA_DIR}/summary_{name}.json")
    print(f"[{name}] {n} cells, {len(hv)} HVG, elbow PC{e}", flush=True)
    return info, vr


def combine():
    """Combine the per-dataset summaries into pca5k_summary.json and .csv and draw the elbow plot of all datasets (elbow_all.png)."""
    infos, vrs = [], {}
    for n in LOADERS:
        p = f"{PCA_DIR}/summary_{n}.json"
        if os.path.exists(p):
            infos.append(json.load(open(p)))
            vrs[n] = np.load(f"{PCA_DIR}/{n}_pca5k.npz")["variance_ratio"]
    if not infos:
        return
    json.dump(infos, open(f"{PCA_DIR}/.pca5k_summary.tmp", "w"), indent=1)
    os.replace(f"{PCA_DIR}/.pca5k_summary.tmp", f"{PCA_DIR}/pca5k_summary.json")
    pd.DataFrame(infos).to_csv(f"{PCA_DIR}/.pca5k_summary.tmp.csv", index=False)
    os.replace(f"{PCA_DIR}/.pca5k_summary.tmp.csv", f"{PCA_DIR}/pca5k_summary.csv")
    k = len(vrs)
    cols = 5
    rows = int(np.ceil(k / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    for i, (n, vr) in enumerate(vrs.items()):
        a = ax[i // cols, i % cols]
        e = [x for x in infos if x["dataset"] == n][0]
        a.plot(np.arange(1, N_PC + 1), vr * 100, "o-", ms=2.5)
        a.axvline(e["elbow_pc"], color="r", ls="--", lw=1)
        a.set_title(f"{n} (n={e['n_cells']:,}; elbow PC{e['elbow_pc']})", fontsize=9)
        a.set_xlabel("PC"); a.set_ylabel("% variance")
    for j in range(k, rows * cols):
        ax[j // cols, j % cols].axis("off")
    fig.suptitle("PCA elbow plots, top 5,000 HVGs (log1p CP10k, scaled, 50 PCs)")
    fig.tight_layout(); fig.savefig(f"{PCA_DIR}/.elbow_all.tmp.png", dpi=110); plt.close(fig)
    os.replace(f"{PCA_DIR}/.elbow_all.tmp.png", f"{PCA_DIR}/elbow_all_datasets.png")


# %% Main
if __name__ == "__main__":
    args = sys.argv[1:]
    skip_combine = "--no-combine" in args       # parallel runs: combine once at the end
    args = [a for a in args if a != "--no-combine"]
    if args == ["combine"]:
        combine()
    else:
        for n in args:
            run(n)
        if not skip_combine:
            combine()
