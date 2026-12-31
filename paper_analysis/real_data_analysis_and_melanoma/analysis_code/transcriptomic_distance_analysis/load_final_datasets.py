#!/usr/bin/env python3
"""Loads the final count matrix of every dataset of the transcriptomic distance figure (Figure 4).

Used by : pca_on_top_5000_variable_genes.py and distance_of_clonal_and_random_pairs.py.
Use     : final_counts(name) -> counts (cells x genes), cell ids, gene names, observation table with a column "sample". Names: the keys of LOADERS.
Paths   : TWINFER_PROJECT_ROOT (required). QCV_FIN = another folder with the final data, QCV_OUT = another output folder.
"""
# %% Imports
import os
import sys

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

# %% Settings
ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE = f"{ROOT}/final_figure_data/real_data_analysis_and_melanoma"
FIN = os.environ.get("QCV_FIN", f"{FIGURE}/final_data")
OUT = os.environ.get("QCV_OUT", f"{FIGURE}/analysis_data/transcriptomic_distance_analysis")
PETRACER_STAGES = ["E9.5"]


# %% Functions
def read_h5ad_csr(path, group="X"):
    """CSR group of an h5ad -> scipy csr (no anndata/pandas dependence on obs)."""
    with h5py.File(path, "r") as f:
        g = f[group]
        shape = tuple(g.attrs["shape"])
        return sp.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)


def read_h5ad_obs_var(path):
    """Read only obs and var of an h5ad file; returns (obs, var)."""
    import anndata as ad
    with h5py.File(path, "r") as f:
        obs = ad.io.read_elem(f["obs"])
        var = ad.io.read_elem(f["var"])
    return obs, var


def load_filtered(folder, matrix, sample):
    """Counts and labels written by the preprocessing scripts: matrix (.mtx), cells.txt, genes.txt, obs_metadata.csv.

    ``sample``: column of obs_metadata.csv that becomes the column "sample".
    """
    X = sio.mmread(f"{folder}/{matrix}").tocsr()
    cells = open(f"{folder}/cells.txt").read().splitlines()
    genes = open(f"{folder}/genes.txt").read().splitlines()
    obs = pd.read_csv(f"{folder}/obs_metadata.csv", index_col=0)
    assert X.shape == (len(cells), len(genes)) and list(obs.index) == cells
    obs["sample"] = obs[sample]
    return X, cells, genes, obs


def load_spacebar():
    """5 tissue sections (cell_by_gene CSV: object_id + targeted gene panel + barcode-call columns), restricted to the genes
    common to all 5 sections."""
    panels = []
    d = f"{FIN}/melanoma_xenograft_SpaceBar"
    for i in range(1, 6):
        f = f"{d}/Section{i}_cell_by_gene_clustered.csv"
        hd = open(f).readline().rstrip("\n").split(",")
        j = [k for k, x in enumerate(hd) if x.startswith("bc_")][0]
        panels.append(hd[2:j])
    common = [g for g in panels[0] if all(g in p for p in panels)]
    mats, cells, lab = [], [], []
    for i in range(1, 6):
        df = pd.read_csv(f"{d}/Section{i}_cell_by_gene_clustered.csv", usecols=["object_id"] + common, index_col="object_id")
        mats.append(sp.csr_matrix(df[common].to_numpy(dtype=np.float32)))
        cells += [f"Section{i}:{c}" for c in df.index]; lab += [f"Section{i}"] * len(df)
    obs = pd.DataFrame({"sample": lab}, index=cells)
    return sp.vstack(mats).tocsr(), cells, common, obs


def load_celltag():
    """CellTag (celltag_clones_repaired_nopad.h5ad; values are log1p CP10k, not counts); sample = day."""
    f = f"{FIN}/mouse_LSK_CellTag/celltag_clones_repaired_nopad.h5ad"
    obs, var = read_h5ad_obs_var(f)
    obs = obs.copy()
    obs["sample"] = "day" + obs["Time point"].astype(str)
    return read_h5ad_csr(f, "X"), list(obs.index), list(var.index), obs


def load_dna_typewriter():
    """DNA Typewriter: counts of the cells of the sister pairs and of the single cells; sample = sequencing experiment (exp1 and exp2 are cells of the same embryo)."""
    d = f"{FIN}/mouse_embryo_DTT"
    z = np.load(f"{d}/counts_sister_pairs_and_single_cells.npz", allow_pickle=True)
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    cells = pd.read_csv(f"{d}/counts_sister_pairs_and_single_cells_cells.csv")
    m = pd.read_csv(f"{d}/matrix_column_to_ensembl.csv").sort_values("matrix_column_0based")
    assert X.shape == (len(cells), len(m))
    obs = cells.set_index("cell_id")
    obs["sample"] = [c.split("_")[0] for c in obs.index]
    return X, list(obs.index), m["rowname"].tolist(), obs


def load_petracer(stage):
    """PEtracer: replicates R1, R2 and R3 of one stage together (the gene list is the same in every file)."""
    mats, cells, obs_all, genes = [], [], [], None
    for r in (1, 2, 3):
        f = f"{FIN}/mouse_embryo_PEtracer/{stage}-R{r}.h5td"
        obs, var = read_h5ad_obs_var(f)
        if genes is None:
            genes = list(var.index)
        assert list(var.index) == genes, f"{f}: gene list differs from R1"
        mats.append(read_h5ad_csr(f, "X"))
        cells += list(obs.index)
        o = obs.copy()
        o["sample"] = stage
        obs_all.append(o[["sample"]])
    assert len(set(cells)) == len(cells), "cell ids not unique across replicates"
    X = sp.vstack(mats, format="csr")   # >2^31 nonzeros for E9.5 -> scipy switches to int64 indices
    return X, cells, genes, pd.concat(obs_all)


def load_t_cell():
    """T-cell progenitors: T1 and T2 after filtering; cell ids 'T1|<barcode>-1'."""
    mats, cells, obs_all, genes = [], [], [], None
    for s in ("T1", "T2"):
        f = f"{FIN}/t_cell_Michaels_counts/michaels_{s}_qc.h5ad"
        obs, var = read_h5ad_obs_var(f)
        genes = genes or list(var.index)
        assert list(var.index) == genes
        mats.append(read_h5ad_csr(f, "X"))
        cells += list(obs.index)
        o = obs.copy()
        o["sample"] = s
        obs_all.append(o)
    return sp.vstack(mats, format="csr"), cells, genes, pd.concat(obs_all)


def final_counts(name):
    """Counts (cells x genes), cell ids, gene names and observation table (with "sample") of one dataset."""
    return LOADERS[name]()


# %% Datasets
LOADERS = {
    "melanoma_treated_FM01": lambda: load_filtered(f"{FIN}/melanoma_treated_FM01/qc_filtered", "fm01_qc_counts.mtx", "replicate"),            # melanoma, vemurafenib-treated
    "melanoma_untreated_FM06": lambda: load_filtered(f"{FIN}/melanoma_untreated_FM06/qc_filtered", "fm06_qc_counts.mtx", "replicate"),            # melanoma, untreated
    "breast_cancer_Watermelon_naive": lambda: load_filtered(f"{FIN}/breast_cancer_Watermelon_naive/qc_filtered", "watermelon_naive_qc_counts.mtx", "sample"),
    "mouse_LSK_LARRY": lambda: load_filtered(f"{FIN}/mouse_LSK_LARRY/filtered", "larry_qc_counts.mtx", "library"),
    "mouse_LSK_CellTag": load_celltag,
    "mouse_embryo_DTT": load_dna_typewriter,
    "t_cell_Michaels": load_t_cell,
    "melanoma_xenograft_SpaceBar": load_spacebar,
    **{f"mouse_embryo_PEtracer_{stage}": (lambda stage=stage: load_petracer(stage)) for stage in PETRACER_STAGES},
}
