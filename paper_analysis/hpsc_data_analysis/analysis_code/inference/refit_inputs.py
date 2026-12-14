#!/usr/bin/env python3
"""Gene list and inputs of the GRNBoost2 / GENIE3 / SCODE fits on the upper-half heritable genes.

Genes    : genes of the TF pairs (Stage I, h > 0 in both genes) in which BOTH genes have h at 0 h of at least the median over the genes of those pairs.
Values   : log1p(counts per 10,000), every cell with a clone label of both time points.
SCODE    : time = min(diffusion pseudotime, 0.3) / 0.3.
Inputs   : tf_pairs.py output, h5ad, preprocessing/clone_labels.csv, analysis_data/inference/pseudotime.csv (from pseudotime.py).
Outputs  : analysis_data/inference/refit/inputs/{genes.txt, expr.npz, scode/{expr.tsv, time.tsv, genes.txt}}
Usage    : python refit_inputs.py [--pairs FOLDER] [--out FOLDER]      Runtime: about 2 minutes, < 4 GB."""
# %% Imports
import argparse
from pathlib import Path
import anndata as ad, h5py, numpy as np, pandas as pd
from common import DATA, OUT, PRE, pre

# %% Settings
PSEUDOTIME_CLIP = 0.3


# %% Functions
def upper_half_genes(pair_folder):
    """Genes of the pairs whose two heritabilities are at least the median over all genes; returns (genes, number of pairs, median)."""
    p = pd.read_csv(pair_folder / "tf_stage1_pairs.csv.gz", usecols=["x", "y", "h0_x", "h0_y"])
    p = p[(p.h0_x > 0) & (p.h0_y > 0)]
    h = pd.concat([p[["x", "h0_x"]].set_axis(["g", "h"], axis=1), p[["y", "h0_y"]].set_axis(["g", "h"], axis=1)]).drop_duplicates("g").set_index("g").h
    t = p[(p.h0_x >= h.median()) & (p.h0_y >= h.median())]
    return sorted(set(t.x) | set(t.y)), len(t), float(h.median())


def expression(genes):
    """Expression matrix (cells with a clone x ``genes``) read from the h5ad file."""
    table = pd.read_csv(PRE / "clone_labels.csv", keep_default_na=False)
    rows = np.flatnonzero(table.clone.values != "")
    with h5py.File(pre.path("h5ad"), "r") as f:
        names = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
        position = pd.Series(np.arange(len(names)), index=names)
        column = -np.ones(len(names), int); column[position[genes].values] = np.arange(len(genes))
        X = np.zeros((len(rows), len(genes)), np.float32)
        for k, r in enumerate(rows):
            a, b = ptr[r], ptr[r + 1]; j = f["X/indices"][a:b]; v = f["X/data"][a:b].astype(float); m = column[j] >= 0
            X[k, column[j[m]]] = np.log1p(v[m] / v.sum() * 1e4)
    return X, table.cell.values[rows]


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT / "refit/inputs")
    a = ap.parse_args()
    genes, n_pairs, median = upper_half_genes(a.pairs)
    X, cells = expression(genes)
    time = pd.read_csv(OUT / "pseudotime.csv").set_index("cell").dpt.reindex(cells)
    assert time.notna().all()
    s = a.out / "scode"; s.mkdir(parents=True, exist_ok=True)
    for folder in (a.out, s): (folder / "genes.txt").write_text("\n".join(genes) + "\n")
    np.savez_compressed(a.out / "expr.npz", X=X, genes=np.array(genes), cells=cells)
    t = np.minimum(time.values, PSEUDOTIME_CLIP) / PSEUDOTIME_CLIP
    pd.DataFrame({"cell": cells, "t": t}).to_csv(s / "time.tsv", sep="\t", header=False, index=False)
    with open(s / "expr.tsv", "w") as f:
        for i in range(0, X.shape[1], 500): pd.DataFrame(X[:, i:i + 500].T).to_csv(f, sep="\t", header=False, index=False, float_format="%.8g")
    print(n_pairs, "pairs | median h", round(median, 6), "|", len(genes), "genes |", len(cells), "cells ->", a.out)
