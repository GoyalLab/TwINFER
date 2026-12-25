#!/usr/bin/env python3
"""Clone label of every cell of the two-time-point hESC endoderm dataset, from the lineage-barcode reads, with singletCode.

Steps   : 1. one row per (cellID, UMI, barcode) of the barcode read table of each sample (reads of one UMI counted once);
          2. one singletCode call on the pooled table of both samples (thresholds: settings.json, clone_singletcode);
          3. across-sample criterion: a cell with several barcodes whose barcode combination recurs in the other sample is a singlet
             (singletcode_cross_sample_rescue.py);
          4. clone label by singlet category: a cell kept for one dominant barcode -> that barcode (most unique UMIs, ties alphabetical);
             every other singlet -> all of its barcodes, sorted and joined.
Source  : port of original_scripts/endo2_cross_sample_singletcode.py (INPUT=umis, ENDO_CATEGORIES=1).
Inputs  : settings.json: barcode_reads_clones/<sample>/stepThreeStarcodeShavedReads.txt, h5ad (cell names and time points).
Output  : final_figure_data/hesc_data_analysis/preprocessing/clone_labels.csv (cell, timepoint, clone, singlet_category; all cells of the h5ad)
          + singletCode's own category files in preprocessing/singletcode/.
Usage   : python call_clones.py      Requires: anndata, h5py, pandas, singletCode.      Runtime: a few minutes, about 4 GB."""
# %% Imports
import contextlib, io, sys
from pathlib import Path
import anndata as ad, h5py, numpy as np, pandas as pd
import singletCode
from settings import OUT, ROOT, SETTINGS, path

sys.path.insert(0, str(ROOT / "code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code/FateMap_FM01_FM06_Watermelon"))
from singletcode_cross_sample_rescue import apply_cross_sample_rescue

# %% Settings
DATASET = "endo2"

# %% Main
if __name__ == "__main__":
    samples, column = SETTINGS["samples"], SETTINGS["barcode_column_clones"]
    reads = {}
    for s in samples:
        parts = []
        for chunk in pd.read_csv(path("barcode_reads_clones") / s / "stepThreeStarcodeShavedReads.txt", sep="\t", usecols=["cellID", "UMI", column], chunksize=500000):
            parts.append(chunk[["cellID", "UMI", column]].set_axis(["cellID", "UMI", "barcode"], axis=1).drop_duplicates())
        reads[s] = pd.concat(parts, ignore_index=True).drop_duplicates(ignore_index=True)
        print(s, len(reads[s]), "unique (cell, UMI, barcode)", flush=True)
    sheet = pd.concat([reads[s][["cellID", "barcode"]].assign(sample=s) for s in samples], ignore_index=True)
    work = OUT / "singletcode"; work.mkdir(parents=True, exist_ok=True)
    kw = dict(SETTINGS["clone_singletcode"], output_path=str(work), save_all_singlet_categories=True)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        singletCode.check_sample_sheet(sheet)
        good, _ = singletCode.get_singlets(sheet, dataset_name=DATASET, **kw)
        good = good.copy()
        good["cellID"] = good["sample"].astype(str) + "\t" + good["cellID"].astype(str)        # cell id unique across samples
        good, rescued = apply_cross_sample_rescue(good)
    good["cellID"] = good["cellID"].str.split("\t", n=1).str[1]
    rescued = {tuple(x.split("\t", 1)) for x in rescued}
    singlets = good[good["label"] == "Singlet"]
    joined = singlets.groupby(["sample", "cellID"])["barcode"].apply(lambda b: "".join(sorted(set(b))))
    with h5py.File(path("h5ad"), "r") as f:
        obs = ad.io.read_elem(f["obs"])
    timepoint = obs["timepoint"].astype(str).to_numpy()
    clone, category = pd.Series("", index=obs.index), pd.Series("", index=obs.index)
    for s, t in samples.items():
        read_set = lambda kind: {l.strip() for l in open(work / f"{DATASET}__{s}__{kind}.txt") if l.strip()}
        kinds = {k: read_set(k) for k in ("single_barcode_singlets", "dominant_umi_singlets", "multi_barcode_singlets")}
        across = {c for ss, c in rescued if ss == s}
        cells = set(singlets.loc[singlets["sample"] == s, "cellID"])
        assert set().union(across, *kinds.values()) == cells, "singletCode's category files do not add up to the singlets"
        u = reads[s][reads[s].cellID.isin(cells)].groupby(["cellID", "barcode"]).size().rename("n").reset_index()
        top = u.sort_values(["cellID", "n", "barcode"], ascending=[True, False, True]).groupby("cellID").barcode.first()
        for name, row in obs[timepoint == t].iterrows():
            c = str(row["cell_id"])
            if c not in cells: continue
            if c in kinds["dominant_umi_singlets"]:
                clone[name], category[name] = top[c], "dominant barcode"
            else:
                label = joined[(s, c)]
                clone[name] = label
                category[name] = "combination across samples" if c in across else "combination in a sample" if c in kinds["multi_barcode_singlets"] else "one barcode"
    out = pd.DataFrame({"cell": obs.index.astype(str), "timepoint": timepoint, "clone": clone.to_numpy(), "singlet_category": category.to_numpy()})
    out.to_csv(OUT / "clone_labels.csv", index=False)
    for t in ("T0", "T15"):
        v = out[(out.timepoint == t) & (out.clone != "")].clone.value_counts()
        print(t, "cells with a clone", int(v.sum()), "| clones", len(v), "| clones of >= 2 cells", int((v >= 2).sum()))
    a, b = (set(out[(out.timepoint == t) & (out.clone != "")].clone) for t in ("T0", "T15"))
    print("clones at both times", len(a & b))
