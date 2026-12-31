#!/usr/bin/env python3
"""Shared / unshared decomposition of 16 example TF-target pairs in vemurafenib-treated and untreated melanoma (Figure 4).

Figure   : real_data_analysis_and_melanoma (Figure 4): plot data of plot_code/plot_melanoma_example_pairs.py.
Pairs    : 9 "unshared" pairs (unshared part >> shared part) and 7 "shared" pairs (shared >> unshared), see PAIRS.
Scoring  : twinfer infer_with_twinfer(setting="single_time_point") with the package settings, set explicitly: variance="exact" (exact within-clone SD of
           rho_Delta) and include_singletons=False (only cells of clones with >= 2 cells, so rho = rho_s + rho_Delta x sqrt((1 - h_x)(1 - h_y))). Values: CP10k (counts x 1e4 /
           total counts of the cell) of the barcoded cells. A pair's statistics do not depend on the other genes, so only these genes are scored.
Columns  : rho = co-expression (Spearman over the cells of clones with >= 2 cells), rho_s = shared part, rho_minus_rho_s = unshared part (rho_Delta x sqrt((1 - h_x)(1 - h_y))),
           rho_Delta = within-clone correlation, z_* = z-scores.
Outputs  : analysis_data/melanoma_example_pairs/example_pairs_{treated,untreated}.csv   every statistic of the 16 pairs
           plot_data/melanoma_example_pairs_{treated,untreated}.csv   panel, pair, rho, rho_s, rho_minus_rho_s, rho_Delta, z_rho_s, z_rho_Delta
Usage    : python3 score_example_pairs.py [OUT_DIR]      (OUT_DIR: write analysis_data/ and plot_data/ there; login node, about a minute per sample)
Requires : the twinfer package (pip install -e package/; REMINDER: pip install twinfer once released), numpy, pandas, scipy.
"""
# %% Imports
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

# %% Settings
REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "package"))
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer

ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE_DATA = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
STUDY_NAME = {"treated": "FM01", "untreated": "FM06"}      # name in GEO; part of the names of the saved data folders. Same pairs in both; "panel" = group chosen in treated cells
PAIRS = [("unshared", "VDR", "WRAP53"), ("unshared", "VDR", "PPT1"), ("unshared", "REST", "PML"), ("unshared", "REST", "SPCS3"),
         ("unshared", "AR", "FBXO33"), ("unshared", "AR", "WDR92"), ("unshared", "TEAD4", "SHB"), ("unshared", "TEAD1", "RAB6A"),
         ("unshared", "FOS", "HEBP1"), ("shared", "VDR", "SOX4"), ("shared", "REST", "LAMP1"), ("shared", "REST", "APEX1"),
         ("shared", "AR", "CDH19"), ("shared", "AR", "IGFBP7"), ("shared", "TEAD4", "RHNO1"), ("shared", "TEAD1", "RAB7A")]
LABEL = {"WDR92": "DNAAF10"}                                  # current HGNC symbol shown in the figure


# %% Functions
def score(sample, out_root):
    """Shared / unshared decomposition of the example pairs of one sample (treated or untreated): CP10k values of the barcoded cells, the z-scores and correlations of each pair; returns the table."""
    study = STUDY_NAME[sample]
    QC = os.path.join(FIGURE_DATA, "final_data", f"melanoma_{sample}_{study}", "qc_filtered")
    X = sio.mmread(os.path.join(QC, f"{study.lower()}_qc_counts.mtx"))
    genes = np.array(open(os.path.join(QC, "genes.txt")).read().split())
    obs = pd.read_csv(os.path.join(QC, "obs_metadata.csv"), index_col=0, dtype={"replicate": str})
    X = (X if X.shape[0] == len(obs) else X.T).tocsr().astype(np.float32)
    clone = obs["fatemap_clone_singletcode"].astype(str).to_numpy()
    barcoded = np.flatnonzero(((pd.Series(clone).str.len() > 0) & (pd.Series(clone) != "nan")).to_numpy())
    X, clone = X[barcoded], clone[barcoded]
    total = np.asarray(X.sum(1)).ravel()
    total[total == 0] = 1
    tfs = sorted({p[1] for p in PAIRS})
    names = sorted({p[2] for p in PAIRS} | set(tfs))
    index = {g: i for i, g in enumerate(genes)}
    values = X[:, [index[g] for g in names]].toarray() * (1e4 / total)[:, None]
    table = pd.DataFrame(values.astype(np.float64), columns=names)
    table.insert(0, "clone_id", clone)
    print(f"{sample}: {len(clone):,} barcoded cells, {pd.Series(clone).nunique():,} clones", flush=True)
    res = infer_with_twinfer(table, names, setting="single_time_point", regulators=tfs, targets=names, variance="exact", include_singletons=False)
    res = res.rename(columns={"gene_x": "TF", "gene_y": "gene"})
    P = pd.DataFrame(PAIRS, columns=["panel", "TF", "gene"]).merge(res, on=["TF", "gene"], how="left", validate="one_to_one")
    assert P.rho.notna().all(), "a pair was not scored"
    P.insert(3, "gene_label", P.gene.replace(LABEL))
    out = os.path.join(out_root, "analysis_data", "melanoma_example_pairs")
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out_root, "plot_data"), exist_ok=True)
    P.to_csv(os.path.join(out, f"example_pairs_{sample}.csv"), index=False)
    plot = P.assign(pair=P.TF + "–" + P.gene_label, rho_minus_rho_s=P.rho - P.rho_s)[["panel", "pair", "rho", "rho_s", "rho_minus_rho_s", "rho_Delta", "z_rho_s", "z_rho_Delta"]]
    name = f"melanoma_example_pairs_{sample}.csv"
    plot.to_csv(os.path.join(out_root, "plot_data", name), index=False)
    print("wrote", out, "and plot_data/" + name)


# %% Main
if __name__ == "__main__":
    for sample in STUDY_NAME:
        score(sample, sys.argv[1] if len(sys.argv) > 1 else FIGURE_DATA)
