#!/usr/bin/env python3
"""TF -> gene edges of the two-time-point hESC endoderm analysis from ChIP-Atlas "target genes" tables.

Data    : ChIP-Atlas (https://chip-atlas.org), Target Genes, hg38, TSS +- 5 kb: one table per antigen (gene x experiment binding score), and the
          experiment list (experimentList.tab).
Filters : experiments of genome hg38 and antigen class "TFs and others", from every cell type;
          TFs of the Lambert et al. 2018 catalogue; genes that ChIP-Atlas or the catalogue has under another name are matched with gene_names_to_match.csv;
          TBXT and ZUP1 from the peak files of their experiments (chip_atlas_peak_targets.py);
          TF and target detected in >= 5 % of the 15 h cells that carry a clone label;
          edge kept if the highest binding score over the experiments is >= 100; no self edges; no MALAT1, NEAT1, XIST, FIRRE or mitochondrial targets.
Inputs  : settings.json (chipatlas_*, tf_catalogue, h5ad); preprocessing/gene_names_to_match.csv (match_gene_names.py), preprocessing/clone_labels.csv (call_clones.py), or --clone-column (a column that must exist in the h5ad obs).
Output  : final_figure_data/hesc_data_analysis/preprocessing/chip_atlas_tf_gene_edges.tsv (TF, target)
Usage   : python3 chip_atlas_edges.py [--clone-column COLUMN] [--out FILE]      Requires: anndata, h5py, numpy, pandas.      Runtime: about 5 minutes, < 3 GB."""
# %% Imports
import argparse
from pathlib import Path
import anndata as ad, h5py, numpy as np, pandas as pd
from settings import OUT, SETTINGS, path


# %% Functions
def detected_genes(clone_column):
    """Genes detected in >= min_detection of the cells of the detection time point that carry a clone label."""
    chip = SETTINGS["chip"]
    with h5py.File(path("h5ad"), "r") as f:
        obs = ad.io.read_elem(f["obs"]); genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
        if clone_column:
            clone = obs[clone_column].astype(object).where(obs[clone_column].notna(), "").astype(str).to_numpy()
        else:
            table = pd.read_csv(OUT / "clone_labels.csv", keep_default_na=False)
            assert (table.cell.values == obs.index.astype(str).values).all()
            clone = table.clone.to_numpy()
        rows = np.flatnonzero((obs.timepoint.astype(str).to_numpy() == chip["detection_timepoint"]) & (clone != ""))
        count = np.zeros(len(genes))
        for r in rows:
            count[np.unique(f["X/indices"][ptr[r]:ptr[r + 1]])] += 1
    print(len(rows), "cells for detection", flush=True)
    return {g for g, v in zip(genes, count / len(rows)) if v >= chip["min_detection"]}


def experiments():
    """Set of experiment ids of the ChIP-Atlas list with the genome and antigen class of the settings."""
    chip, keep = SETTINGS["chip"], set()
    with open(path("chipatlas_experiment_list"), encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 6 and p[1] == chip["genome"] and p[2] == chip["antigen_class"]: keep.add(p[0])
    return keep


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clone-column", help="h5ad obs column to use as the clone label instead of clone_labels.csv")
    ap.add_argument("--out", type=Path, default=OUT / "chip_atlas_tf_gene_edges.tsv")
    a = ap.parse_args()
    chip = SETTINGS["chip"]
    seen = detected_genes(a.clone_column)
    other = pd.read_csv(path("gene_names_to_match"))
    tfs = {l.strip().upper() for l in open(path("tf_catalogue")) if l.strip()} | set(other.gene[other.use == "TF"])
    chip_names = other[other.use == "ChIP-Atlas gene"].set_index("other_name").gene.to_dict()        # name in ChIP-Atlas -> name in the data
    keep = experiments()
    excluded = set(chip["excluded_targets"]); prefixes = tuple(chip["excluded_prefixes"])
    edges = {}
    tables = [fn for folder in ("chipatlas_target_dir", "chipatlas_from_peaks_dir") for fn in sorted(path(folder).glob(f"{chip['genome']}_*.tsv"))]
    for fn in tables:
        tf = fn.stem[len(chip["genome"]) + 1:]; tf = chip_names.get(tf, tf)
        if tf not in seen or tf not in tfs: continue
        with open(fn, encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n").split("\t")
            cols = [i for i, h in enumerate(header) if i >= 2 and h.split("|")[0] in keep]
            if not cols: continue
            for line in f:
                p = line.rstrip("\n").split("\t")
                y = chip_names.get(p[0], p[0])
                if y not in seen or y == tf or y in excluded or y.upper().startswith(prefixes): continue
                for i in cols:
                    try:
                        if float(p[i]) >= chip["min_score"]:
                            edges.setdefault(tf, set()).add(y); break
                    except (ValueError, IndexError):
                        continue
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as o:
        for t in sorted(edges):
            for y in sorted(edges[t]): o.write(f"{t}\t{y}\n")
    print(len(seen), "genes detected |", len(edges), "TFs |", sum(map(len, edges.values())), "edges ->", a.out)
