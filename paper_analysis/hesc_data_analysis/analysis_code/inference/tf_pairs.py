#!/usr/bin/env python3
"""Heritability of every gene and Stage I of every ChIP TF -> target edge.

Heritability : h at 0 h and 15 h, twin cells only.
Stage I      : Spearman rho and z_rho at 15 h, twin cells only; a pair passes if its Benjamini-Hochberg q-value over all ChIP pairs is <= stage1_fdr (settings.json).
Twin scores  : for the passing pairs, z_rho_s (shared part) and z_rho_Delta (unshared part) at 15 h, twin cells only, package defaults.
Inputs       : preprocessing/ (clone_labels.csv, chip_atlas_tf_gene_edges.tsv), h5ad.
Outputs      : analysis_data/inference/{gene_heritability.csv, tf_stage1_pairs.csv.gz, stage1_cutoff.csv (smallest |z_rho| that passes)}
Usage        : python3 tf_pairs.py [--edges FILE] [--out FOLDER]      Runtime: about 5 minutes, < 4 GB."""
# %% Imports
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from common import CFG, OUT, PRE, TWINS, Data, clone_twin_stats_matrix
from twinfer.inference.coexpression_decomposition_z_scores import q_values_of_z_rho

# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edges", type=Path, default=PRE / "chip_atlas_tf_gene_edges.tsv")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    d = Data()
    h0, h15 = d.heritability("T0"), d.heritability("T15")
    pd.DataFrame({"h0": h0, "h15": h15}).rename_axis("gene").to_csv(a.out / "gene_heritability.csv")
    e = d.edges(a.edges)
    print(len(d.genes), "universe genes |", {t: len(c) for t, c in d.clone.items()}, "cells |", len(d.cross), "clones at both times |", len(e), "ChIP edges", flush=True)
    rho, z = np.empty(len(e)), np.empty(len(e))
    for x, ix in e.groupby("x").indices.items():
        s = TWINS(d.X["T15"][:, [d.u[x]]].astype(float), d.X["T15"][:, d.u[e.y.values[ix]].values].astype(float), d.clone["T15"], keys=["rho", "z_rho"])
        rho[ix], z[ix] = s["rho"].ravel(), s["z_rho"].ravel()
    p = e.assign(s15_rho=rho, s15_z_rho=z)
    p = p[q_values_of_z_rho(z) <= CFG["stage1_fdr"]].reset_index(drop=True)
    cutoff = p.s15_z_rho.abs().min()
    pd.DataFrame({"fdr": [CFG["stage1_fdr"]], "z_rho_cutoff": [cutoff], "pairs_tested": [len(e)], "pairs_passed": [len(p)]}).to_csv(a.out / "stage1_cutoff.csv", index=False)
    for k in ("tw15_z_rho_s", "tw15_z_rho_Delta"): p[k] = np.nan
    for x, ix in p.groupby("x").indices.items():
        s = clone_twin_stats_matrix(d.X["T15"][:, [d.u[x]]].astype(float), d.X["T15"][:, d.u[p.y.values[ix]].values].astype(float), d.clone["T15"], keys=["z_rho_s", "z_rho_Delta"])
        p.loc[ix, "tw15_z_rho_s"], p.loc[ix, "tw15_z_rho_Delta"] = s["z_rho_s"].ravel(), s["z_rho_Delta"].ravel()
    p["h0_x"], p["h0_y"] = h0.reindex(p.x).values, h0.reindex(p.y).values
    p.to_csv(a.out / "tf_stage1_pairs.csv.gz", index=False)
    print("Stage I pairs", len(p), "| |z_rho| cutoff", round(cutoff, 3), "| with h > 0 in both genes", int(((p.h0_x > 0) & (p.h0_y > 0)).sum()), "| TFs", p.x.nunique())
