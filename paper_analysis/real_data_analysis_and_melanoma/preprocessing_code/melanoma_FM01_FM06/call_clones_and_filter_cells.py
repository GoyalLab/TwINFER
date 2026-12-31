#!/usr/bin/env python3
"""Melanoma cells treated with vemurafenib, and untreated (FateMap): raw 10x counts + lineage barcodes -> filtered counts with a clone label per cell.

Steps  : 1. load the counts of replicates A and B;
         2. call clones with singletCode on the whole barcode table, including samples without RNA data;
         3. keep cells that pass the mitochondrial cutoff, have a clone label and pass the gene cutoffs (SETTINGS; from the table of the FateMap authors).
Input  : raw_data/FateMap_GEO_and_barcode_tables (GEO GSE233766 and the barcode tables of the FateMap study).
Output : <REBUILD>/<melanoma_treated_FM01 or melanoma_untreated_FM06>/qc_filtered/: counts (.mtx), genes.txt, cells.txt, obs_metadata.csv (clone label: fatemap_clone_singletcode).
Run    : python3 call_clones_and_filter_cells.py treated        (or untreated; launcher: run_call_clones_and_filter_cells.sbatch)
"""
# %% Imports
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from real_data_paths import FATEMAP_RAW, REBUILD
from shared_functions import call_clones, cell_quality, load_10x_counts, read_barcode_table, write_counts

# %% Settings
BARCODES = os.path.join(FATEMAP_RAW, "Processed_FM01_FM03_FM04_FM05_FM06_FM08_FM09_FM10")
SETTINGS = {
    # study_name: name of the sample in GEO and in the saved data; barcode_samples: ALL sample numbers of the barcode table (noRNA = no RNA data)
    "treated": dict(study_name="FM01", counts={"A": "GSM7434407_FM01_A_1uMPLX", "B": "GSM7434408_FM01_B_1uMPLX"},
                    barcode_table="FM01/stepFourStarcodeShavedReads.txt", barcode_samples={1: "A", 2: "B", 3: "S3_noRNA", 4: "S4_noRNA"},
                    max_mito_percent=26.0, min_genes=200, max_genes=7200, min_umi=None),
    "untreated": dict(study_name="FM06", counts={"A": "GSM7434419_FM06_A_WM989Naive", "B": "GSM7434420_FM06_B_WM989Naive"},
                      barcode_table="FM06/stepThreeStarcodeShavedReads.txt", barcode_samples={1: "A", 2: "B"},
                      max_mito_percent=21.0, min_genes=200, max_genes=5000, min_umi=3),
}


# %% Functions
def main(condition):
    """Build the filtered counts and clone labels of one condition ("treated" or "untreated")."""
    s = SETTINGS[condition]
    data = {r: load_10x_counts(os.path.join(FATEMAP_RAW, prefix + "_")) for r, prefix in s["counts"].items()}
    genes = data["A"].var_names
    assert (genes == data["B"].var_names).all()
    X = sp.vstack([d.X for d in data.values()]).tocsr()
    cell = np.concatenate([d.obs_names.to_numpy() for d in data.values()])
    replicate = np.concatenate([[r] * d.n_obs for r, d in data.items()])

    clones, rescued = call_clones(read_barcode_table(os.path.join(BARCODES, s["barcode_table"]), s["barcode_samples"]), s["study_name"], s["min_umi"])
    label = clones.to_dict()
    has_clone = np.array([key in label for key in zip(replicate, cell)])
    mito, n_genes, total = cell_quality(X, genes)
    pass_mito = mito <= s["max_mito_percent"]
    keep = pass_mito & has_clone & (n_genes >= s["min_genes"]) & (n_genes <= s["max_genes"])

    keys = list(zip(replicate[keep], cell[keep]))
    obs = pd.DataFrame({"replicate": replicate[keep], "cell_barcode": cell[keep], "pct_counts_mt": mito[keep], "n_genes": n_genes[keep],
                        "total_counts": total[keep], "fatemap_clone_singletcode": [label[k] for k in keys],
                        "criterion4_rescued": [k in rescued for k in keys]}, index=[f"{r}:{c}" for r, c in keys])
    summary = dict(condition=condition, study_name=s["study_name"], raw_cells=len(cell), after_mito=int(pass_mito.sum()),
                   after_clone_calling=int((pass_mito & has_clone).sum()), final_cells=int(keep.sum()), clones=int(obs.fatemap_clone_singletcode.nunique()),
                   rescued_cells=len(rescued), max_mito_percent=s["max_mito_percent"], min_genes=s["min_genes"], max_genes=s["max_genes"],
                   singletcode_min_umi=s["min_umi"] or "chosen by singletCode")
    write_counts(os.path.join(REBUILD, f"melanoma_{condition}_{s['study_name']}", "qc_filtered"), f"{s['study_name'].lower()}_qc_counts.mtx", X[np.flatnonzero(keep)], genes, obs, summary)
    print(summary, flush=True)


# %% Main
if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SETTINGS:
        sys.exit(__doc__)
    main(sys.argv[1])
