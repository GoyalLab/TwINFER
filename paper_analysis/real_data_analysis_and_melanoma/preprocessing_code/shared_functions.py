"""Functions used by the preprocessing scripts of several datasets: loading 10x counts, calling clones with singletCode, filtering cells.

Used by : melanoma_FM01_FM06, breast_cancer_Watermelon, mouse_LSK_LARRY, mouse_LSK_CellTag, t_cell_Michaels, and hesc_data_analysis/preprocessing_code.
singletCode is imported inside the functions that need it, because the CellTag environment does not have it.
"""
# %% Imports
import json
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io as sio


# %% Functions
def load_10x_counts(prefix, suffix=r"-1$"):
    """Counts (cells x genes), gene symbols and cell barcodes of one Cell Ranger matrix.

    ``prefix`` is everything before matrix.mtx.gz; ``suffix`` is the ending removed from the cell barcodes, so that they match the lineage-barcode table.
    """
    adata = sc.read_mtx(f"{prefix}matrix.mtx.gz").T
    features = pd.read_csv(f"{prefix}features.tsv.gz", sep="\t", header=None)
    barcodes = pd.read_csv(f"{prefix}barcodes.tsv.gz", sep="\t", header=None)
    assert adata.shape == (len(barcodes), len(features))
    adata.var_names = features[1].to_numpy()
    adata.var_names_make_unique()
    adata.obs_names = barcodes[0].str.replace(suffix, "", regex=True).to_numpy()
    assert adata.obs_names.is_unique
    return adata


def read_barcode_table(path, samples, barcode_column="BC50StarcodeD8"):
    """Lineage-barcode table of the FateMap study as a singletCode sheet (cellID, barcode, sample), one row per UMI.

    ``samples`` maps the sample numbers of the table to labels; other sample numbers are left out.
    """
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    sample_column = "SampleNum" if "SampleNum" in header else "sampleNum"
    umi = ["UMI"] if "UMI" in header else []
    table = pd.read_csv(path, sep="\t", usecols=["cellID", *umi, barcode_column, sample_column])
    if not umi:                                  # every row is already one UMI
        table["UMI"] = range(len(table))
    table = table[table[sample_column].isin(samples)].copy()
    table["sample"] = table[sample_column].map(samples)
    table = table.drop_duplicates(["cellID", "UMI", barcode_column, "sample"]).rename(columns={barcode_column: "barcode"})
    return table[["cellID", "barcode", "sample"]].reset_index(drop=True)


def rescue_multi_barcode_cells(good):
    """Keep a cell with several barcodes if the same barcode combination is found in another sample.

    singletCode compares barcode combinations only inside one sample. A cell is identified by sample + cell barcode, because cells of different samples
    can have the same cell barcode. Returns the singletCode table with the new labels, and the rescued cells as a set of (sample, cellID).
    """
    from singletCode.count_doublets_utils_copy import extract_two_barcode_singlets, generate_barcode_combo

    good = good.copy()
    good["cellID"] = good["sample"].astype(str) + "\t" + good["cellID"].astype(str)
    multiplets = good.loc[good["label"] == "Multiplet", "cellID"].unique().tolist()
    rescued = extract_two_barcode_singlets(*generate_barcode_combo(multiplets, good))
    good.loc[good["cellID"].isin(rescued), "label"] = "Singlet"
    good["cellID"] = good["cellID"].str.split("\t", n=1).str[1]
    return good, {tuple(cell.split("\t", 1)) for cell in rescued}


def call_clones(sheet, name, min_umi=None):
    """singletCode on all samples together, then the rescue across samples.

    ``min_umi=None`` lets singletCode choose its UMI cutoff. Returns the clone label of every single cell (index: sample, cellID; cells with several
    barcodes get all of them, sorted and joined) and the rescued cells.
    """
    import singletCode

    singletCode.check_sample_sheet(sheet)
    good, _ = singletCode.get_singlets(sheet, dataset_name=name, **({} if min_umi is None else {"min_umi_cutoff": min_umi}))
    good, rescued = rescue_multi_barcode_cells(good)
    singlets = good[good["label"] == "Singlet"]
    return singlets.groupby(["sample", "cellID"])["barcode"].apply(lambda b: "".join(sorted(set(b)))), rescued


def cell_quality(X, genes):
    """Per cell: % of counts from mitochondrial genes (MT- / mt-), number of genes detected, total counts."""
    mito = pd.Series(genes).str.upper().str.startswith("MT-").to_numpy()
    assert mito.any(), "no mitochondrial genes found"
    X = X.tocsr()
    total = np.asarray(X.sum(axis=1)).ravel().astype(float)
    mito_counts = np.asarray(X[:, mito].sum(axis=1)).ravel().astype(float)
    percent = np.divide(100.0 * mito_counts, total, out=np.zeros_like(total), where=total > 0)
    return percent, np.asarray((X > 0).sum(axis=1)).ravel(), total


def write_counts(folder, matrix_name, X, genes, obs, summary=None):
    """Write counts (.mtx), genes.txt, cells.txt, obs_metadata.csv and, if given, preprocessing_summary.json."""
    assert obs.index.is_unique and X.shape == (len(obs), len(genes))
    os.makedirs(folder, exist_ok=True)
    sio.mmwrite(os.path.join(folder, matrix_name), X)
    for name, values in (("genes.txt", genes), ("cells.txt", obs.index)):
        with open(os.path.join(folder, name), "w") as handle:
            handle.write("\n".join(values) + "\n")
    obs.to_csv(os.path.join(folder, "obs_metadata.csv"))
    if summary is not None:
        with open(os.path.join(folder, "preprocessing_summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)
