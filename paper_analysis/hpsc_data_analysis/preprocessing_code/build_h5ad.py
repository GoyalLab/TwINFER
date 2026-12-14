#!/usr/bin/env python3
"""Count matrix of the two-time-point hPSC endoderm dataset from the Cell Ranger output.

QC      : cellranger filtered_feature_bc_matrix.h5 of each sample; cells with < 20 % mitochondrial counts (genes MT-*) and >= 200 detected genes.
          X = raw UMI counts; obs names = <timepoint>_<Cell Ranger barcode>.
Source  : port of the count part of original_scripts/build_endo_dataset.py. Clone labels are made separately (call_clones.py).
Inputs  : settings.json: cellranger_dir/<sample>/outs/filtered_feature_bc_matrix.h5.
Output  : final_figure_data/hpsc_data_analysis/preprocessing/endo2_counts_mito20_min200genes.h5ad
Usage   : python build_h5ad.py      Requires: anndata, scanpy.      Runtime: a few minutes."""
# %% Imports
import anndata as ad, scanpy as sc, scipy.sparse as ss
from settings import OUT, SETTINGS, path

# %% Settings
MAX_PCT_MITO, MIN_GENES = 20, 200

# %% Main
if __name__ == "__main__":
    blocks = []
    for sample, timepoint in SETTINGS["samples"].items():
        a = sc.read_10x_h5(path("cellranger_dir") / sample / "outs/filtered_feature_bc_matrix.h5")
        a.var_names_make_unique()
        a.var["mt"] = a.var_names.str.startswith("MT-")
        sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
        a = a[(a.obs.pct_counts_mt < MAX_PCT_MITO) & (a.obs.n_genes_by_counts >= MIN_GENES)].copy()
        barcode = a.obs_names.str.replace("-1", "", regex=False)
        a.obs["cell_id"], a.obs["timepoint"] = barcode.values, timepoint
        a.obs_names = [f"{timepoint}_{b}" for b in a.obs_names]
        a.obs = a.obs[["cell_id", "n_genes_by_counts", "pct_counts_mt", "timepoint", "total_counts", "total_counts_mt"]]
        blocks.append(a)
        print(sample, "->", timepoint, a.n_obs, "cells", flush=True)
    c = ad.concat(blocks, join="outer")
    c.X = ss.csr_matrix(c.X)
    c.obs["timepoint"] = c.obs["timepoint"].astype("category")
    OUT.mkdir(parents=True, exist_ok=True)
    c.write_h5ad(OUT / "endo2_counts_mito20_min200genes.h5ad")
    print("written", c.shape)
