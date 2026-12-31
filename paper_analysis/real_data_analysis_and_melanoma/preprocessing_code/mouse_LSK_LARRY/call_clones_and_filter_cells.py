#!/usr/bin/env python3
"""Mouse LSK cells (LARRY; Weinreb et al. 2020; days 2, 4, 6): combined counts + lineage barcodes -> filtered counts with a clone label per cell.

Steps  : 1. keep cells with the minimum total counts of the original paper (MIN_COUNTS, by day; its Table 1);
         2. call clones with singletCode (barcodes with >= 3 UMIs) on the barcode table of these cells, all libraries together;
         3. keep cells with <= 20 % mitochondrial counts, a clone label and >= 200 genes.
Input  : output of build_larry_matrix.py: <REBUILD>/mouse_LSK_LARRY/processed (LARRY_PROCESSED = another folder).
Output : <REBUILD>/mouse_LSK_LARRY/filtered/: larry_qc_counts.mtx, genes.txt, cells.txt, obs_metadata.csv (clone label: larry_clone_singletcode),
         preprocessing_summary.json.
Run    : python3 call_clones_and_filter_cells.py        (launcher: run_call_clones_and_filter_cells.sbatch)
"""
# %% Imports
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from real_data_paths import REBUILD
from shared_functions import call_clones, cell_quality, write_counts

# %% Settings
PROCESSED = os.environ.get("LARRY_PROCESSED", os.path.join(REBUILD, "mouse_LSK_LARRY", "processed"))
OUTPUT = os.path.join(REBUILD, "mouse_LSK_LARRY", "filtered")
MIN_COUNTS = {"2": 500, "4": 300, "6": 300}          # day: minimum total counts of a cell
MIN_BARCODE_UMI, MAX_MITO_PERCENT, MIN_GENES = 3, 20.0, 200


# %% Functions
def cells_with_enough_counts(library, total):
    """True for cells at or above the minimum total counts of their day (library names look like LSK_d2_1)."""
    return total >= np.array([MIN_COUNTS[name.split("_d")[1][0]] for name in library])


def clones_of_cells(library, barcode):
    """Clone labels and rescued cells, from the barcode reads of the given cells only."""
    reads = pd.read_csv(os.path.join(PROCESSED, "umi_table.csv"))
    chosen = set(zip(library, barcode))
    reads = reads[[key in chosen for key in zip(reads["sample"], reads["cellID"])]].reset_index(drop=True)
    return call_clones(reads, "LARRY", MIN_BARCODE_UMI)


def main():
    """Build the filtered counts and clone labels."""
    X = sio.mmread(os.path.join(PROCESSED, "larry_combined_counts.mtx")).tocsr()
    genes = open(os.path.join(PROCESSED, "genes.txt")).read().split()
    obs = pd.read_csv(os.path.join(PROCESSED, "obs_metadata.csv"), index_col=0)
    assert open(os.path.join(PROCESSED, "cells.txt")).read().split() == list(obs.index)
    library, barcode = obs["library"].to_numpy(), obs.index.str.split(":", n=1).str[1].to_numpy()

    mito, n_genes, total = cell_quality(X, genes)
    enough = cells_with_enough_counts(library, total)
    clones, rescued = clones_of_cells(library[enough], barcode[enough])
    label = clones.to_dict()
    keys = list(zip(library, barcode))
    has_clone = np.array([key in label for key in keys])
    pass_mito = enough & (mito <= MAX_MITO_PERCENT)
    keep = pass_mito & has_clone & (n_genes >= MIN_GENES)

    kept = [key for key, k in zip(keys, keep) if k]
    obs = obs[keep].assign(pct_counts_mt=mito[keep], n_genes=n_genes[keep], singlet_label="Singlet", larry_clone_singletcode=[label[k] for k in kept],
                           criterion4_rescued=[k in rescued for k in kept])
    summary = dict(raw_cells=len(keep), enough_counts=int(enough.sum()), after_mito=int(pass_mito.sum()), after_clone_calling=int((pass_mito & has_clone).sum()),
                   final_cells=int(keep.sum()), clones=int(obs.larry_clone_singletcode.nunique()), rescued_cells=len(rescued), min_counts_by_day=MIN_COUNTS,
                   singletcode_min_umi=MIN_BARCODE_UMI, max_mito_percent=MAX_MITO_PERCENT, min_genes=MIN_GENES)
    write_counts(OUTPUT, "larry_qc_counts.mtx", X[np.flatnonzero(keep)], genes, obs, summary)
    print(summary, flush=True)


# %% Main
if __name__ == "__main__":
    main()
