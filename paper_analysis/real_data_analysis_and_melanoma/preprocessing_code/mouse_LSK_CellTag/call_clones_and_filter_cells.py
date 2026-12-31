#!/usr/bin/env python3
"""Mouse LSK cells (CellTag-multi; Jindal et al. 2023; days 2.5 and 5): Cell Ranger matrices + CellTag reads -> filtered cells with a clone label.

Steps  : 1. CellTags of every cell: a tag counts if it has more than 1 UMI in the cell (rule of the original paper);
         2. match these cells to the Cell Ranger matrices. Day 2.5 has one matrix. Day 5 has eight, and the CellTag table does not say which one a cell is
            from, so a day 5 cell is kept only if its cell barcode is in exactly one of them;
         3. keep cells with <= 20 % mitochondrial counts and >= 200 genes;
         4. call clones with the functions of the original authors (celltag_authors_clone_functions.py): cells with 2-25 tags, linked if the Jaccard similarity
            of their tags is >= 0.6; connected cells form a clone. Clones among the 10 largest with < 20 % of the possible links are split into groups in
            which all cells are linked to each other;
         5. add the cell types and the clone labels published by the original authors.
Input  : raw_data/CellTag3_GEO_copy: 9 Cell Ranger h5 files (GEO GSM6681127-GSM6681135), all_samples.csv, hsc.rna&atac.r1&2_master_v2.csv.
Output : <REBUILD>/mouse_LSK_CellTag/: celltag_clones_repaired_nopad.h5ad (log1p of counts per 10,000; the file used in the figure) and
         celltag_clones_repaired_nopad_counts.h5ad (counts, genes with at least one count). Clone label: repaired_clone (empty = no clone).
Run    : python3 call_clones_and_filter_cells.py        (launcher: run_call_clones_and_filter_cells.sbatch; python 3.10 with igraph < 0.10)
"""
# %% Imports
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celltag_authors_clone_functions import call_clones, fix_sparse_clones, ident_sparse_clones, jaccard_similarities, table_to_spmtx
from real_data_paths import CELLTAG_GEO, REBUILD
from shared_functions import cell_quality

# %% Settings
OUTPUT = os.path.join(REBUILD, "mouse_LSK_CellTag")
# lane: GEO file, library and number of the lane in the authors' clone table
LANES = {"": ("GSM6681127_d2_5", "d2_5", "1"),
         "s1": ("GSM6681128_d5_1", "d5r1", "1"), "s2": ("GSM6681129_d5_2", "d5r1", "2"),
         "s3": ("GSM6681130_d5_3", "d5r1", "3"), "s4": ("GSM6681131_d5_4", "d5r1", "4"),
         "s5": ("GSM6681132_d5_5", "d5r2", "1"), "s6": ("GSM6681133_d5_6", "d5r2", "2"),
         "s7": ("GSM6681134_d5_7", "d5r2", "3"), "s8": ("GSM6681135_d5_8", "d5r2", "4")}
DAY2_SAMPLE, DAY5_SAMPLES = "d2-RNA-5", ["d5-RNA-1", "d5-RNA-2"]          # sample names in all_samples.csv
MIN_TAG_UMI, MAX_MITO_PERCENT, MIN_GENES = 2, 20.0, 200
MIN_TAGS, MAX_TAGS, MIN_JACCARD = 2, 25, 0.6
N_LARGEST_CLONES, MIN_LINK_DENSITY = 10, 0.2
LYMPHOID = ["Lym", "Ccr7_DC"]                                             # cell types of the authors that are pooled as Lymphoid


# %% Functions
def load_lanes():
    """The nine Cell Ranger matrices, with cell barcodes without the -1 ending."""
    lanes = {}
    for lane, (name, _, _) in LANES.items():
        lanes[lane] = sc.read_10x_h5(os.path.join(CELLTAG_GEO, f"{name}_filtered_feature_bc_matrix.h5"))
        lanes[lane].obs_names = lanes[lane].obs_names.str.replace(r"-\d+$", "", regex=True)
    return lanes


def cells_with_tags(lanes):
    """One row per cell with CellTags that is found in one matrix: lane, cell barcode and tags (joined with commas)."""
    reads = pd.read_csv(os.path.join(CELLTAG_GEO, "all_samples.csv"), usecols=["sample", "cellID", "barcode"])      # one row per UMI
    reads = reads[reads["sample"].isin([DAY2_SAMPLE, *DAY5_SAMPLES])]
    umis = reads.groupby(["sample", "cellID", "barcode"]).size()
    tags = umis[umis >= MIN_TAG_UMI].reset_index().groupby(["sample", "cellID"])["barcode"].agg(",".join)           # tags are in alphabetical order
    lanes_of = {}
    for lane in list(LANES)[1:]:
        for barcode in lanes[lane].obs_names:
            lanes_of.setdefault(barcode, []).append(lane)
    day2 = set(lanes[""].obs_names)
    rows = []
    for (sample, barcode), cell_tags in tags.items():
        found = ([""] if barcode in day2 else []) if sample == DAY2_SAMPLE else lanes_of.get(barcode, [])
        if len(found) == 1:
            rows.append((f"{found[0]}:{barcode}" if found[0] else barcode, found[0], barcode, cell_tags))
    cells = pd.DataFrame(rows, columns=["name", "lane", "barcode", "tags"]).set_index("name")
    return cells[~cells.index.duplicated(keep=False)].rename_axis(None)              # the same barcode in both day 5 samples: not clear which cell it is


def counts_of_cells(lanes, cells):
    """Counts (cells x genes) of the given cells and the gene table; genes are matched by gene id, because their order differs between the matrices."""
    genes = lanes[""].var.copy()
    shared = set.intersection(*(set(a.var["gene_ids"]) for a in lanes.values()))
    genes = genes[genes["gene_ids"].isin(shared)]
    blocks, order = [], []
    for lane, rows in pd.Series(np.arange(len(cells)), index=cells.index).groupby(cells["lane"]):
        adata = lanes[lane]
        columns = pd.Index(adata.var["gene_ids"]).get_indexer(genes["gene_ids"])
        blocks.append(adata.X.tocsr()[adata.obs_names.get_indexer(cells["barcode"].iloc[rows.to_numpy()])][:, columns])
        order.append(rows.to_numpy())
    X = sp.vstack(blocks, format="csr")[np.argsort(np.concatenate(order))]
    X.sort_indices()
    genes.index = ad.utils.make_index_unique(pd.Index(genes.index))
    return X.astype(np.float32), genes


def clones_from_tags(tags):
    """Clone number of every cell in a clone (index: cell name), called with the functions of the original authors."""
    table = tags.str.split(",").explode()
    has_tag, names, _ = table_to_spmtx(table.index.to_numpy(), table.to_numpy(), np.ones(len(table), dtype=int))
    n_tags = np.asarray(has_tag.sum(axis=1)).ravel()
    eligible = (n_tags >= MIN_TAGS) & (n_tags <= MAX_TAGS)
    jaccard = jaccard_similarities(has_tag[eligible].tocsc().astype(np.float64).transpose())
    jaccard.setdiag(0)
    jaccard.eliminate_zeros()
    # lower triangle: every pair once. The authors' function keeps pairs above the cutoff; 1e-9 lower also keeps pairs with a similarity of exactly 0.6.
    graph, clones = call_clones(sp.tril(jaccard), names[eligible], jac_th=MIN_JACCARD - 1e-9, return_graph=True)
    clones["edge.den"] = clones["edge.den"].astype(float)
    per_clone = clones.groupby("clone.id").agg(**{"size": ("cell.bc", "size"), "edge.den": ("edge.den", "first")}).reset_index()
    print(f"clones before splitting: {len(per_clone)}, cells {len(clones)}, largest {per_clone['size'].max()}", flush=True)
    sparse = ident_sparse_clones(per_clone, n_largest=N_LARGEST_CLONES, density_th=MIN_LINK_DENSITY)
    if sparse is not None:
        print(f"split clones: {len(sparse)}", flush=True)
        clones = fix_sparse_clones(graph, sparse["clone.id"].to_numpy().astype(int))
        assert len(clones), "the authors' clone splitting failed (its message is printed above)"
    return pd.Series(clones["clone.id"].to_numpy(dtype=float), index=clones["cell.bc"].to_numpy())


def published_labels(cells):
    """Clone number and cell type of every cell in the clone table of the original authors (empty if the cell is not in it)."""
    table = pd.read_csv(os.path.join(CELLTAG_GEO, "hsc.rna&atac.r1&2_master_v2.csv"))
    table = table[table["assay"] == "rna"]
    table[["library", "barcode", "number"]] = table["cell.bc"].str.extract(r"^(.+)-rna-([ACGT]{16})-(\d+)$").to_numpy()
    by_library = table[~table.duplicated(["library", "barcode"], keep=False)].set_index(["library", "barcode"])["clone.id"]
    by_lane = table.drop_duplicates(["library", "number", "barcode"], keep="last").set_index(["library", "number", "barcode"])["cell_type2"]
    library, number = (cells["lane"].map({lane: value[i] for lane, value in LANES.items()}) for i in (1, 2))
    clone = by_library.reindex(pd.MultiIndex.from_arrays([library, cells["barcode"]])).to_numpy(dtype=float)
    return clone, by_lane.reindex(pd.MultiIndex.from_arrays([library, number, cells["barcode"]])).to_numpy(dtype=object)


def cell_table(cells):
    """The columns saved with the cells: time point, cell type and clone labels."""
    day2 = (cells["lane"] == "").to_numpy()
    published_clone, cell_type = published_labels(cells)
    cell_type = pd.Series(cell_type, index=cells.index).fillna("Unknown").replace(dict.fromkeys(LYMPHOID, "Lymphoid")).mask(day2, "Undifferentiated")
    obs = pd.DataFrame({"Time point": np.where(day2, 2, 4), "experimental_day": np.where(day2, 2.5, 5.0), "Cell type annotation": cell_type,
                        "published_clone": published_clone}, index=cells.index)
    clones = clones_from_tags(cells["tags"])
    assert clones.index.is_unique and clones.index.isin(cells.index).all()
    obs["repaired_clone"] = clones.reindex(cells.index)
    return obs


def main():
    """Build the filtered matrix with clone labels."""
    lanes = load_lanes()
    cells = cells_with_tags(lanes)
    X, genes = counts_of_cells(lanes, cells)
    mito, n_genes, total = cell_quality(X, genes.index)
    keep = (mito <= MAX_MITO_PERCENT) & (n_genes >= MIN_GENES)
    X, cells, total = X[np.flatnonzero(keep)], cells[keep], total[keep]
    print(f"cells with tags in one matrix: {len(keep)}; after mitochondrial and gene filters: {len(cells)}", flush=True)
    obs = cell_table(cells)
    in_clone = obs["repaired_clone"].dropna()
    print(f"cells in a clone: {len(in_clone)}, clones: {in_clone.nunique()}, largest: {in_clone.value_counts().max()}", flush=True)

    os.makedirs(OUTPUT, exist_ok=True)
    detected = np.asarray((X > 0).sum(axis=0)).ravel() > 0
    ad.AnnData(X=X[:, detected], obs=obs.copy(), var=genes[detected].copy()).write_h5ad(os.path.join(OUTPUT, "celltag_clones_repaired_nopad_counts.h5ad"))
    normalized = (sp.diags(1e4 / total.astype(np.float32)) @ X).tocsr()
    normalized.data = np.log1p(normalized.data)
    ad.AnnData(X=normalized.astype(np.float32), obs=obs, var=genes).write_h5ad(os.path.join(OUTPUT, "celltag_clones_repaired_nopad.h5ad"))


# %% Main
if __name__ == "__main__":
    main()
