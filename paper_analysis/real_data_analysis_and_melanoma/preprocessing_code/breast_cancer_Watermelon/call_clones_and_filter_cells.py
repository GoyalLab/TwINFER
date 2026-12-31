#!/usr/bin/env python3
"""Breast cancer cells (T47D, Watermelon barcodes; naive, lag, late): raw 10x counts + lineage barcodes -> filtered counts with a clone label per cell.

Steps  : 1. load the counts of the six samples (three stages x two replicates);
         2. call clones with singletCode on the barcode table of all six samples together;
         3. keep cells that pass the mitochondrial cutoff, have a clone label and pass the gene cutoffs (STAGES);
         4. write one folder with all cells and one per stage. The figure uses the naive stage.
Input  : raw_data/Watermelon_cellranger_and_barcodes (Cell Ranger output and Watermelon_barcode_cellID_UMIcounts.csv).
Output : <REBUILD>/breast_cancer_Watermelon/qc_filtered/ and <REBUILD>/breast_cancer_Watermelon_<stage>/qc_filtered/: counts (.mtx), genes.txt, cells.txt,
         obs_metadata.csv (clone label: fatemap_clone_singletcode; replicate 1 / 2 is called A / B in the stage folders).
Run    : python3 call_clones_and_filter_cells.py        (launcher: run_call_clones_and_filter_cells.sbatch)
"""
# %% Imports
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from real_data_paths import REBUILD, WATERMELON_RAW
from shared_functions import call_clones, cell_quality, load_10x_counts, write_counts

# %% Settings
STAGES = {"naive": dict(max_mito_percent=20.0, min_genes=2500, max_genes=7500),
          "lag": dict(max_mito_percent=25.0, min_genes=2500, max_genes=8000),
          "late": dict(max_mito_percent=25.0, min_genes=2500, max_genes=8000)}
SAMPLES = [f"T47D-{stage}-{replicate}" for stage in STAGES for replicate in (1, 2)]


# %% Functions
def main():
    """Build the filtered counts and clone labels of all stages, then write each stage separately."""
    data = {s: load_10x_counts(os.path.join(WATERMELON_RAW, s, ""), suffix=r"-\d+$") for s in SAMPLES}
    genes = data[SAMPLES[0]].var_names
    assert all((genes == d.var_names).all() for d in data.values())
    X = sp.vstack([d.X for d in data.values()]).tocsr()
    cell = np.concatenate([d.obs_names.to_numpy() for d in data.values()])
    sample = np.concatenate([[s] * d.n_obs for s, d in data.items()])
    stage = np.array([s.split("-")[1] for s in sample])

    sheet = pd.read_csv(os.path.join(WATERMELON_RAW, "Watermelon_barcode_cellID_UMIcounts.csv"))[["cellID", "barcode", "sample"]]
    clones, rescued = call_clones(sheet, "Watermelon")
    label = clones.to_dict()
    has_clone = np.array([key in label for key in zip(sample, cell)])
    mito, n_genes, total = cell_quality(X, genes)
    limit = {k: np.array([STAGES[s][k] for s in stage]) for k in ("max_mito_percent", "min_genes", "max_genes")}
    keep = (mito <= limit["max_mito_percent"]) & has_clone & (n_genes >= limit["min_genes"]) & (n_genes <= limit["max_genes"])

    keys = list(zip(sample[keep], cell[keep]))
    obs = pd.DataFrame({"sample": sample[keep], "stage": stage[keep], "replicate": [s.split("-")[2] for s in sample[keep]], "cell_barcode": cell[keep],
                        "pct_counts_mt": mito[keep], "n_genes": n_genes[keep], "total_counts": total[keep],
                        "fatemap_clone_singletcode": [label[k] for k in keys], "criterion4_rescued": [k in rescued for k in keys]},
                       index=[f"{s}:{c}" for s, c in keys])
    X = X[np.flatnonzero(keep)]
    summary = dict(raw_cells=len(cell), final_cells=int(keep.sum()), rescued_cells=len(rescued), stages=STAGES, singletcode_min_umi="chosen by singletCode")
    write_counts(os.path.join(REBUILD, "breast_cancer_Watermelon", "qc_filtered"), "watermelon_qc_counts.mtx", X, genes, obs, summary)
    print(summary, flush=True)

    obs["replicate_orig"] = obs["replicate"]
    obs["replicate"] = obs["replicate"].map({"1": "A", "2": "B"})
    for name in STAGES:
        chosen = (obs["stage"] == name).to_numpy()
        write_counts(os.path.join(REBUILD, f"breast_cancer_Watermelon_{name}", "qc_filtered"), f"watermelon_{name}_qc_counts.mtx", X[chosen], genes, obs[chosen])
        print(name, int(chosen.sum()), "cells", flush=True)


# %% Main
if __name__ == "__main__":
    main()
