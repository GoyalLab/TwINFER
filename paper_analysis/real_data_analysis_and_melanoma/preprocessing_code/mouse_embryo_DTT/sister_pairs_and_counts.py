#!/usr/bin/env python3
"""Mouse embryo E13.5 (DNA Typewriter; Yu et al.): dated lineage tree + GEO matrices -> sister pairs and the counts of their cells.

Steps  : 1. sister pairs: two cells that are the only two children of one node of the tree with all cells. Kept if the node is dated E12.5 or later and both
            cells are in the backbone tree (cells with >= 7 recorder tapes);
         2. counts of the cells in the sister pairs and of the single cells (cells of input_folder/wanted_cells.csv that are not in a pair).
Input  : raw_data/DTT_authors_repo_tree (github.com/shendurelab/dtt-mouse), raw_data/DTT_GEO_GSE341627, input_folder/wanted_cells.csv.
Output : <REBUILD>/mouse_embryo_DTT/: sister_pairs_strict.csv, counts_sister_pairs_and_single_cells.npz (cells x genes),
         counts_sister_pairs_and_single_cells_cells.csv.
Run    : python3 sister_pairs_and_counts.py        (launcher: run_sister_pairs_and_counts.sbatch)
"""
# %% Imports
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from real_data_paths import DTT_GEO, DTT_REPO, INPUT, REBUILD

# %% Settings
SUPPORT = os.path.join(DTT_REPO, "support_data")
OUTPUT = os.path.join(REBUILD, "mouse_embryo_DTT")
MIN_NODE_AGE = 12.5                                              # embryonic day
N_PROCESSES = 8                                                  # GEO matrices read at the same time


# %% Functions
def find_sister_pairs():
    """Sister pairs of the tree with all cells: node, its age, the two cells, their cell types, and whether both cells are in the backbone tree."""
    sys.path.insert(0, os.path.join(DTT_REPO, "tools"))
    from tree_io import load_tree                                # the authors' tree reader
    tree = load_tree(os.path.join(SUPPORT, "merged_full_placed.nwk"))
    parent, is_leaf, names = tree["parent"], tree["is_leaf"], tree["names"]
    has_parent = parent >= 0
    n_children = np.bincount(parent[has_parent], minlength=len(parent))
    n_cells = np.bincount(parent[has_parent & is_leaf], minlength=len(parent))
    nodes = np.flatnonzero((n_children == 2) & (n_cells == 2))
    cells = np.flatnonzero(is_leaf & has_parent)
    cells = cells[np.argsort(parent[cells], kind="stable")]
    first = np.searchsorted(parent[cells], nodes)
    pairs = pd.DataFrame({"node": nodes, "age": tree["time"][nodes], "cell_A": names[cells[first]], "cell_B": names[cells[first + 1]]})

    cell_type = pd.read_csv(os.path.join(SUPPORT, "cell_metadata.v8.txt.gz"), sep="\t", usecols=["cell_id", "celltype"]).set_index("cell_id")["celltype"]
    pairs["celltype_A"], pairs["celltype_B"] = pairs["cell_A"].map(cell_type), pairs["cell_B"].map(cell_type)
    backbone = load_tree(os.path.join(SUPPORT, "merged_minB2h_lineage_constrained.nwk"))
    backbone = set(backbone["names"][backbone["is_leaf"]])
    pairs["in_backbone"] = pairs["cell_A"].isin(backbone) & pairs["cell_B"].isin(backbone)
    return pairs


def count_differing_edits(pairs):
    """Number of recorder sites that are read in both cells of a pair and differ (-1 if a cell has no recorder data)."""
    data = np.load(os.path.join(SUPPORT, "newcode_v8_all.npz"), allow_pickle=True)
    code, row = data["code"], {cell: i for i, cell in enumerate(data["cell_ids"])}
    a, b = pairs["cell_A"].map(row), pairs["cell_B"].map(row)
    known = (a.notna() & b.notna()).to_numpy()
    sites_a, sites_b = (code[rows[known].astype(int).to_numpy()].reshape(known.sum(), -1) for rows in (a, b))
    differing = np.full(len(pairs), -1)
    differing[known] = ((sites_a >= 0) & (sites_b >= 0) & (sites_a != sites_b)).sum(axis=1)
    return differing


def read_counts(task):
    """Counts of the wanted cells in one GEO matrix, as (row in the output, gene, count), and the number of genes. ``task``: cell file, wanted cells."""
    cell_file, wanted = task
    matrix_file = cell_file.replace(".df_cell.csv.gz", ".gene_count.mtx.gz")
    cells = pd.read_csv(cell_file, header=None)[0].astype(str)
    row = cells.map({cell: i for i, cell in enumerate(wanted)}).fillna(-1).to_numpy(dtype=np.int64)
    n_cells, n_genes, _ = pd.read_csv(matrix_file, sep=" ", header=None, skiprows=1, nrows=1).iloc[0].astype(int)
    assert n_cells == len(cells)
    parts = []
    for chunk in pd.read_csv(matrix_file, sep=" ", header=None, skiprows=2, dtype=np.int32, chunksize=10_000_000):
        chunk = chunk.to_numpy()
        rows = row[chunk[:, 0] - 1]
        parts.append(np.column_stack([rows, chunk[:, 1] - 1, chunk[:, 2]])[rows >= 0])
    print(f"{os.path.basename(cell_file)}: {(row >= 0).sum()} of {n_cells} cells wanted", flush=True)
    return np.concatenate(parts), n_genes, row[row >= 0]


def main():
    """Write the sister pairs and the counts of their cells."""
    os.makedirs(OUTPUT, exist_ok=True)
    pairs = find_sister_pairs()
    late = pairs["age"] >= MIN_NODE_AGE
    print(f"sister pairs: {len(pairs)}, node E{MIN_NODE_AGE} or later: {late.sum()}", flush=True)
    pairs = pairs[late & pairs["in_backbone"]].copy()
    print(f"both cells in the backbone tree: {len(pairs)}", flush=True)
    pairs["same_type"] = pairs["celltype_A"] == pairs["celltype_B"]
    pairs["n_discordant_sites"] = count_differing_edits(pairs)
    pairs.to_csv(os.path.join(OUTPUT, "sister_pairs_strict.csv"), index=False)

    twins = [*pairs["cell_A"], *pairs["cell_B"]]
    pool = pd.read_csv(os.path.join(INPUT, "wanted_cells.csv"))
    singles = pool.loc[~pool["in_pair"], "cell_id"].tolist()
    wanted = twins + singles
    print(f"cells of sister pairs: {len(twins)}, single cells: {len(singles)}", flush=True)

    with Pool(N_PROCESSES) as processes:
        parts, n_genes, found = zip(*processes.map(read_counts, [(f, wanted) for f in sorted(glob.glob(os.path.join(DTT_GEO, "*.df_cell.csv.gz")))]))
    assert sorted(np.concatenate(found)) == list(range(len(wanted))), "every wanted cell must be in exactly one GEO matrix"
    rows, genes, values = np.concatenate(parts).T
    X = sp.csr_matrix((values.astype(np.float32), (rows, genes)), shape=(len(wanted), n_genes[0]))
    sp.save_npz(os.path.join(OUTPUT, "counts_sister_pairs_and_single_cells.npz"), X)
    pd.DataFrame({"cell_id": wanted, "role": ["twin"] * len(twins) + ["singleton"] * len(singles), "total_counts": np.asarray(X.sum(axis=1)).ravel()}).to_csv(
        os.path.join(OUTPUT, "counts_sister_pairs_and_single_cells_cells.csv"), index=False)


# %% Main
if __name__ == "__main__":
    main()
