#!/usr/bin/env python3
"""Loaders for the real-data "units" of Figure 5: one unit = one sample / time point / cell type scored on its own.

Figure   : real_data_analysis_and_melanoma (Figure 5), covariance decomposition of real data.
Purpose  : turn every final data object into the same four things the decomposition needs -- a cells x genes COUNT matrix, the gene symbols,
           one clone label per cell, and the total counts per cell -- so that select_candidate_pairs.py and run_covariance_decomposition.py
           do not need to know where a dataset comes from. The units are defined in input_folder/units.csv (one row per unit).
Input    : final_figure_data/real_data_analysis_and_melanoma/final_data/ (symbolic links to the final objects, see preprocessing_code/README.md)
           and input_folder/units.csv.  Columns of units.csv:
             unit, loader, path, file, sample_filter ("column=value", empty = all cells), clone_column, normalisation (cp10k | raw),
             genome (hg38 | mm10), chipatlas_class, chipatlas_celltypes (";"-separated, empty = every cell type of the class),
             candidate_mode (chipatlas | file | all_pairs), candidate_file, max_clone_size, max_clones, tf_min_detection, gene_min_detection, notes
Loaders  : fatemap_mtx    qc_filtered folder (raw counts mtx, genes.txt, obs_metadata.csv): FM01, FM06, Watermelon stages
           h5ad_counts    h5ad with raw counts in X (hPSC endoderm, yscher)
           larry          LARRY filtered folder (mtx); sample_filter on the library day ("day=2")
           celltag3       the authors' repaired CellTag3 h5ad (X = log1p CP10k, converted back to CP10k)
           michaels       yscher's QC h5ads + cell_to_clone.csv (T1, T2)
           novo           per-sample counts.npz of the Novo Nordisk export
           spacebar       the authors' section tables (panel genes, raw counts, clone = bc_cluster)
           dtt            DTT mouse: same-type sister pairs (twins) + singleton cells of one cell type; clone = sister pair
           petrace        PeTrace E9.5: sister groups from the lineage tree (the h5td `clone` column is NOT used), random sample of groups
A clone label of "" means: the cell carries no clone barcode and is not scored (the TwinScore scores every cell that has a clone label,
singletons included).
Gene symbols: mouse symbols are upper-cased so that they match the human TF list and the exclusion list; duplicated symbols keep the column
with the most counts.
Requires : numpy, pandas, scipy, h5py, anndata (twinfer-code environment).
"""
# %% Imports
import sys
import json
import os
import re
from dataclasses import dataclass

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

# %% Settings
ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
FINAL = os.path.join(FIGURE, "final_data")
INPUT = os.path.join(FIGURE, "input_folder")
SEED = 0                                  # random subsamples (oversized clones, PeTrace sister groups) use this seed


# %% Functions
@dataclass
class UnitData:
    """One unit ready for the decomposition."""
    counts: sp.csr_matrix       # cells x genes, float32
    genes: np.ndarray           # gene symbols (upper-case for mouse)
    clone: np.ndarray           # one string per cell, "" = no clone label
    cell_ids: np.ndarray
    total: np.ndarray           # total counts per cell over ALL genes of the matrix (for CP10k)
    description: str


# ----------------------------------------------------------------------------- helpers
def read_units(path=None):
    """The unit table (input_folder/units.csv) as a DataFrame indexed by unit name."""
    return pd.read_csv(path or os.path.join(INPUT, "units.csv"), index_col="unit", keep_default_na=False)


def read_h5_group(path, key):
    """obs or var of an h5ad / h5td file as a DataFrame."""
    with h5py.File(path, "r") as f:
        return ad.io.read_elem(f[key])


def read_h5_csr(path, group="X"):
    """CSR matrix stored in an h5ad / h5td group."""
    with h5py.File(path, "r") as f:
        g = f[group]
        return sp.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g.attrs["shape"]))


def apply_filter(table, sample_filter):
    """Boolean row mask for 'column=value' (empty filter = all rows)."""
    if not sample_filter:
        return np.ones(len(table), bool)
    column, value = sample_filter.split("=", 1)
    return (table[column].astype(str) == value).to_numpy()


def clone_strings(values):
    """Clone labels as strings; missing values and 'nan' become ''."""
    s = pd.Series(values).astype(object)
    s = s.where(s.notna(), "").astype(str)
    s[s.str.lower().isin(["nan", "none"])] = ""
    return s.to_numpy()


def finish(counts, genes, clone, cell_ids, upper, description, keep=None):
    """Common last step: optional cell subset, float32 CSR, upper-cased unique gene symbols, total counts over all genes."""
    counts = sp.csr_matrix(counts)
    if keep is not None:
        counts, clone, cell_ids = counts[np.flatnonzero(keep)], clone[keep], np.asarray(cell_ids)[keep]
    genes = np.array([g.upper() for g in genes]) if upper else np.asarray(genes).astype(str)
    counts = counts.astype(np.float32)
    total = np.asarray(counts.sum(axis=1)).ravel()                  # float32 sum over all genes, as in twinscore_pdf_candidates.py
    if len(set(genes)) < len(genes):                 # duplicated symbols: keep the column with the most counts
        by_counts = np.argsort(-np.asarray(counts.sum(axis=0)).ravel(), kind="stable")
        _, first = np.unique(genes[by_counts], return_index=True)
        columns = np.sort(by_counts[first])
        counts, genes = counts[:, columns], genes[columns]
    return UnitData(counts, genes, clone, np.asarray(cell_ids).astype(str), total, description)


# ----------------------------------------------------------------------------- loaders
def load_fatemap_mtx(row):
    """Load a FateMap-style unit: the raw count matrix (cells x genes), genes and clone labels of the row of the unit table, restricted by its sample filter."""
    folder = os.path.join(FINAL, row["path"])
    genes = open(f"{folder}/genes.txt").read().split()
    obs = pd.read_csv(f"{folder}/obs_metadata.csv", index_col=0)
    counts = sio.mmread(f"{folder}/{row['file']}").tocsr()          # cells x genes, raw counts
    assert counts.shape == (len(obs), len(genes)), (counts.shape, len(obs), len(genes))
    return finish(counts, genes, clone_strings(obs[row["clone_column"]]), obs.index, False, f"{row['path']}/{row['file']}",
                  keep=apply_filter(obs, row["sample_filter"]))


def load_h5ad_counts(row):
    """Load a unit stored as h5ad: counts from X, genes from var and clone labels from obs, restricted by the sample filter."""
    path = os.path.join(FINAL, row["path"], row["file"])
    obs, var = read_h5_group(path, "obs"), read_h5_group(path, "var")
    return finish(read_h5_csr(path), var.index, clone_strings(obs[row["clone_column"]]), obs.index, False, f"{row['path']}/{row['file']} X",
                  keep=apply_filter(obs, row["sample_filter"]))


def load_larry(row):
    """Load a LARRY unit: raw counts and clone labels; all libraries of a day form one sample."""
    folder = os.path.join(FINAL, row["path"])
    obs = pd.read_csv(f"{folder}/obs_metadata.csv", index_col=0)
    obs["day"] = obs["library"].astype(str).str.extract(r"_d(\d+)_")[0]          # all libraries of a day are one sample
    counts = sio.mmread(f"{folder}/{row['file']}").tocsr()
    genes = open(f"{folder}/genes.txt").read().split()
    return finish(counts, genes, clone_strings(obs[row["clone_column"]]), obs.index, True, f"{row['path']}/{row['file']}",
                  keep=apply_filter(obs, row["sample_filter"]))


def load_celltag3(row):
    """Load a CellTag3 unit: X (log1p CP10k) is converted back to CP10k with expm1 (ranks and detection are unchanged)."""
    path = os.path.join(FINAL, row["path"], row["file"])
    obs, var = read_h5_group(path, "obs"), read_h5_group(path, "var")
    cp10k = read_h5_csr(path).expm1()                              # X is log1p(CP10k); ranks and detection are unchanged by this
    return finish(cp10k, var.index, clone_strings(obs[row["clone_column"]]), obs.index, True, f"{row['path']}/{row['file']} (X = log1p CP10k, converted back)",
                  keep=apply_filter(obs, row["sample_filter"]))


def load_michaels(row):
    """yscher's QC h5ads (cell id 'T1|<barcode>-1') with the clone labels of cell_to_clone.csv."""
    counts_dir = os.path.join(FINAL, "Michaels_T1T2_counts_yscher")
    sample = row["sample_filter"].split("=", 1)[1]
    path = f"{counts_dir}/michaels_{sample}_qc.h5ad"
    obs, var = read_h5_group(path, "obs"), read_h5_group(path, "var")
    labels = pd.read_csv(os.path.join(FINAL, row["path"], "cell_to_clone.csv"))
    labels = labels[labels["sample"] == sample]
    mapping = dict(zip(labels["cell_barcode"] + "-1", labels["clone_id"].astype(str)))
    ids = [i.split("|", 1)[1] if "|" in i else i for i in obs.index]
    clone = np.array([mapping.get(i, "") for i in ids])
    return finish(read_h5_csr(path), var.index, clone, obs.index, False, f"{path} + {row['path']}/cell_to_clone.csv")


def load_novo(row):
    """Load a Novo Nordisk unit from the qc_filtered folder of the sample named in the sample filter (counts.npz, genes, clone labels)."""
    folder = os.path.join(FINAL, row["path"], "qc_filtered", row["sample_filter"].split("=", 1)[1])
    obs = pd.read_csv(f"{folder}/obs_metadata.csv", index_col=0)
    genes = open(f"{folder}/genes.txt").read().split()
    counts = sp.load_npz(f"{folder}/counts.npz").tocsr()
    return finish(counts, genes, clone_strings(obs[row["clone_column"]]), obs.index, False, f"{folder}/counts.npz")


def cap_clone_sizes(clone, max_size, seed=SEED):
    """Keep at most max_size randomly chosen cells of every clone (smaller clones untouched); returns a boolean mask."""
    keep = np.ones(len(clone), bool)
    rng = np.random.default_rng(seed)
    for label, idx in pd.Series(np.arange(len(clone))).groupby(clone):
        if label != "" and len(idx) > max_size:
            keep[idx.to_numpy()] = False
            keep[rng.choice(idx.to_numpy(), size=max_size, replace=False)] = True
    return keep


def load_spacebar(row):
    """Load a SpaceBar section: the genes common to the five sections (the targeted panel) and the spatial barcode (bc_cluster) as the clone label."""
    section = row["sample_filter"].split("=", 1)[1]
    table_path = os.path.join(FINAL, row["path"], f"{section}_cell_by_gene_clustered.csv")
    header = pd.read_csv(table_path, nrows=0).columns.tolist()
    panel_per_section = []
    for i in range(1, 6):
        h = pd.read_csv(os.path.join(FINAL, row["path"], f"Section{i}_cell_by_gene_clustered.csv"), nrows=0).columns.tolist()
        panel_per_section.append(h[h.index("object_id") + 1:next(k for k, c in enumerate(h) if c.startswith("bc_"))])
    genes = [g for g in panel_per_section[0] if all(g in p for p in panel_per_section)]      # the 114 genes common to the five sections
    table = pd.read_csv(table_path, usecols=["object_id", "bc_cluster"] + genes, index_col="object_id")
    return finish(sp.csr_matrix(table[genes].to_numpy(dtype=np.float32)), genes, clone_strings(table["bc_cluster"]), table.index, False,
                  f"{table_path} (raw counts, {len(genes)} panel genes common to the 5 sections)")


def load_dtt(row):
    """One DTT cell type: twins = both cells of the same-type sister pairs (clone = pair id), singletons = pool cells of that type (one clone each)."""
    folder = os.path.join(FINAL, row["path"])
    celltype = row["sample_filter"].split("=", 1)[1]
    pairs = pd.read_csv(f"{folder}/sister_pairs_strict.csv")
    pairs = pairs[pairs["same_type"] & (pairs["celltype_A"] == celltype)]
    pool = pd.read_csv(os.path.join(INPUT, "wanted_cells.csv"))
    singles = pool[(~pool["in_pair"]) & (pool["celltype"] == celltype)]["cell_id"]
    cells = pd.read_csv(f"{folder}/counts_samecell_analysis_cells.csv")
    z = np.load(f"{folder}/counts_samecell_analysis.npz", allow_pickle=True)
    counts = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    position = pd.Series(np.arange(len(cells)), index=cells["cell_id"])
    clone = {}
    for k, (a, b) in enumerate(zip(pairs["cell_A"], pairs["cell_B"])):
        clone[a] = clone[b] = f"pair_{k}"
    for k, c in enumerate(singles):
        clone[c] = f"single_{k}"
    ids = [c for c in clone if c in position.index]
    columns = pd.read_csv(f"{folder}/matrix_column_to_ensembl.csv").sort_values("matrix_column_0based")
    return finish(counts[position[ids].to_numpy()], columns["gene_short_name"].astype(str).to_numpy(), np.array([clone[c] for c in ids]), ids, True,
                  f"{folder}/counts_samecell_analysis.npz, cell type '{celltype}': {len(pairs)} same-type sister pairs + {len(singles)} singleton cells")


def load_petrace(row):
    """PeTrace stage: sister groups (leaf cells under one parent node of the lineage tree) of R1-R3, max_clones groups chosen at random."""
    stage = row["sample_filter"].split("=", 1)[1]
    max_groups = int(row["max_clones"]) if row["max_clones"] != "" else None
    groups = []
    for r in (1, 2, 3):
        path = os.path.join(FINAL, row["path"], f"{stage}-R{r}.h5td")
        cells = set(read_h5_group(path, "obs").index)
        with h5py.File(path, "r") as f:
            trees = json.loads(f["obst"][()].decode())
        for tree in trees.values():
            for parent, children in tree["edges"].items():
                leaves = [c for c in children if c in cells]
                if len(leaves) >= 2:
                    groups.append((r, leaves))
    rng = np.random.default_rng(SEED)
    if max_groups and len(groups) > max_groups:
        groups = [groups[i] for i in np.sort(rng.choice(len(groups), size=max_groups, replace=False))]
    blocks, ids, clone, genes = [], [], [], None
    for r in (1, 2, 3):
        path = os.path.join(FINAL, row["path"], f"{stage}-R{r}.h5td")
        obs, var = read_h5_group(path, "obs"), read_h5_group(path, "var")
        genes = var.index if genes is None else genes
        wanted = [(g, leaf) for g, (rep, leaves) in enumerate(groups) if rep == r for leaf in leaves]
        position = pd.Series(np.arange(len(obs)), index=obs.index)
        rows_needed = position[[leaf for _, leaf in wanted]].to_numpy()
        order = np.argsort(rows_needed)
        with h5py.File(path, "r") as f:
            indptr = f["X/indptr"][:]
            data, indices = f["X/data"], f["X/indices"]
            parts = []
            for i in rows_needed[order]:
                parts.append((data[indptr[i]:indptr[i + 1]], indices[indptr[i]:indptr[i + 1]]))
        lengths = np.array([len(p[0]) for p in parts])
        block = sp.csr_matrix((np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.r_[0, np.cumsum(lengths)]),
                              shape=(len(parts), len(genes)))
        inverse = np.empty(len(order), int)
        inverse[order] = np.arange(len(order))
        blocks.append(block[inverse])                                  # back to the order of `wanted`
        ids += [f"{stage}-R{r}:{leaf}" for _, leaf in wanted]
        clone += [f"R{r}_group_{g}" for g, _ in wanted]
    return finish(sp.vstack(blocks).tocsr(), genes, np.array(clone), ids, True,
                  f"PeTrace {stage} R1-R3: {len(groups)} sister groups (random sample, seed {SEED}), clone = sister group, not the h5td clone column")


# %% Run
LOADERS = {"fatemap_mtx": load_fatemap_mtx, "h5ad_counts": load_h5ad_counts, "larry": load_larry, "celltag3": load_celltag3,
           "michaels": load_michaels, "novo": load_novo, "spacebar": load_spacebar, "dtt": load_dtt, "petrace": load_petrace}


def load_unit(row):
    """Load one unit (a row of units.csv) and apply the clone-size cap of the row, if any."""
    data = LOADERS[row["loader"]](row)
    if row["max_clone_size"] != "":
        keep = cap_clone_sizes(data.clone, int(row["max_clone_size"]))
        data = UnitData(data.counts[np.flatnonzero(keep)], data.genes, data.clone[keep], data.cell_ids[keep], data.total[keep],
                        data.description + f"; clones capped at {row['max_clone_size']} cells (seed {SEED})")
    return data
