#!/usr/bin/env python3
"""Inputs of the GRNBoost2 / GENIE3 / SCODE fits on all genes.

Genes    : universe genes that are TFs, or non-TF genes not on exclusion list B (POU5F1 is a TF and stays).
Values   : log1p(counts per 10,000), every cell with a clone label of both time points.
SCODE    : (--scode) time = min(diffusion pseudotime, 0.3) / 0.3, from pseudotime.py.
Inputs   : h5ad, preprocessing/clone_labels.csv; with --scode analysis_data/inference/pseudotime.csv.
Outputs  : analysis_data/inference/all_genes/inputs/{genes.txt, expr.npz} and, with --scode, inputs/scode/{expr.tsv, time.tsv, genes.txt}
Usage    : python3 all_gene_inputs.py [--scode]      Runtime: a few minutes, < 4 GB."""
# %% Imports
import argparse
import numpy as np, pandas as pd
from common import OUT, Data, excluded_genes, tf_names
from refit_inputs import PSEUDOTIME_CLIP, expression

# %% Settings
FOLDER = OUT / "all_genes/inputs"


# %% Functions
def all_genes():
    """All genes of the dataset that are TFs or not on the exclusion list, sorted."""
    d = Data(); tfs, excluded = tf_names(), excluded_genes()
    return sorted(g for g in d.genes if g.upper() in tfs or g not in excluded)


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--scode", action="store_true")
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not a.scode:
        genes = all_genes(); X, cells = expression(genes)
        (FOLDER / "genes.txt").write_text("\n".join(genes) + "\n")
        np.savez_compressed(FOLDER / "expr.npz", X=X, genes=np.array(genes), cells=cells)
        print(len(genes), "genes |", len(cells), "cells ->", FOLDER)
    else:
        z = np.load(FOLDER / "expr.npz", allow_pickle=True); X, genes, cells = z["X"], [str(g) for g in z["genes"]], z["cells"].astype(str)
        s = FOLDER / "scode"; s.mkdir(exist_ok=True)
        time = pd.read_csv(OUT / "pseudotime.csv").set_index("cell").dpt.reindex(cells); assert time.notna().all()
        (s / "genes.txt").write_text("\n".join(genes) + "\n")
        pd.DataFrame({"cell": cells, "t": np.minimum(time.values, PSEUDOTIME_CLIP) / PSEUDOTIME_CLIP}).to_csv(s / "time.tsv", sep="\t", header=False, index=False)
        with open(s / "expr.tsv", "w") as f:
            for i in range(0, X.shape[1], 500): pd.DataFrame(X[:, i:i + 500].T).to_csv(f, sep="\t", header=False, index=False, float_format="%.8g")
        print("SCODE inputs written ->", s)
