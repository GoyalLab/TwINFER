#!/usr/bin/env python3
"""Collect the pair distances of the Figure 5 panels into the plot data of the transcriptomic distance figure.

Figure   : real_data_analysis_and_melanoma (Figure 5), clonal-pair vs random-pair transcriptomic distance, one panel per dataset.
Purpose  : no plotting and no new statistics beyond what the plot shows. For each panel it takes the clonal and the random pairs (with the pair
           cap and sampling seed of pair_distance.py), divides every distance by the median clonal-pair distance of that panel
           (so the median clonal pair = 1, column dist_norm) and writes two tables that plot_code/plot_transcriptomic_distance.py reads.
Input    : analysis_data/transcriptomic_distance_analysis/{pca5k/<dataset>_pca5k.npz, pair_distance/<dataset>_pair_distances.csv.gz,
           <dataset>_pair_distance_summary.csv} (made by pca5k.py and pair_distance.py).
           The Watermelon naive panel merges both replicates into ONE sample, so its pairs are recomputed here from the saved PCA (clonal pairs
           are then also counted across replicates when they share a clone barcode).
Output   : plot_data/transcriptomic_distance_pairs.csv.gz    columns panel, pair_type (clonal / random), dist_K (Euclidean distance over all 50 PCs), dist_norm
           plot_data/transcriptomic_distance_panels.csv      one row per panel: dataset, sample, x-axis label, lineage tracing technology, pairs used / available / plotted,
                                                              median clonal distance, two-sided Mann-Whitney p-value (clonal vs random)
Panels   : FM01, FM06, Watermelon naive, hPSC endoderm biased (hPSC_2timepoint_endo_20261024, T0 = 10 h; replaced hPSC T0 of hPSC_endo_yscher), LARRY day 2, CellTag3 day 2, DTT exp1 (sister pairs), PeTrace E9.5 (sister pairs from the tree),
           Michaels T1, SpaceBar section 2 (PANELS below). Pair definitions: clonal pair = two cells of one clone in one sample; DTT and PeTrace have no clone ids
           and use sister cells; random pair = two cells of different clones of the same sample.
Usage    : python build_distance_plot_data.py [--analysis-dir DIR] [--plot-data-dir DIR]
Requires : numpy, pandas, scipy (twinfer-code environment); pair_distance.py and qc_common.py from this folder.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # pair_distance.py and qc_common.py live next to this script
import pair_distance as pdist       # noqa: E402

ROOT = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
FIGURE = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")

PANELS = [  # (panel title, dataset key of pair_distance.py, sample; "MERGE" = both replicates as one sample); order = order in the figure
    ("LARRY day 2", "LARRY", "day2"),
    ("FM01", "FM01", "FM01"),
    ("FM06", "FM06", "FM06"),
    ("CellTag3 day 2", "CellTag3", "day2"),
    ("Watermelon naive", "Watermelon_naive", "MERGE"),
    ("Michaels T1", "Michaels_T1T2", "T1"),
    ("SpaceBar section 2", "SpaceBar", "Section2"),
    ("PeTrace E9.5", "PeTrace_E9.5", "E9.5"),
    ("DTT mouse exp1", "DTT_mouse", "exp1"),
    # [2026-10-25 replaced: hPSC panel = the new hPSC_2timepoint_endo_20261024 dataset, T0 = 10 h] ("hPSC T0", "hPSC_endo_yscher", "T0"),
    # [2026-11-24 replaced: sample = "0 h" of the 2026-11-23 twin/random pairs] ("hPSC endoderm biased 10h", "hPSC_2timepoint_endo_20261024", "T0"),
    ("hPSC endoderm biased 10h", "hPSC_2timepoint_endo_20261024", "0 h"),
]
# hPSC_2timepoint_endo_20261024: pairs come from real_data_scripts/hPSC_2timepoint_endo_20261024/transcriptomic_distance.py
# (same recipe: 5k HVG, 50 PCs, Euclidean, equal random pairs; its PCA is fit on T0 and T15 cells together)
# [2026-11-24 replaced: Oct 24 pairs used the old clone calls]
# ENDO2_PAIRS = os.path.join(ROOT, "analysis_data", "hPSC_2timepoint_endo_20261024", "plot_data", "transcriptomic_distance_pairs.csv.gz")
# 2026-11-24: latest hPSC pairs = real_data_scripts/hPSC_2timepoint_endo_20261024/pca_distance_twins_vs_random.py (yscher's singletCode clones
# min 4 UMI / dominance 50 / diff 0, no size cap; clone-balanced pairs from pair_distance.py; same stored endo2 PCA). Columns timepoint, pair_type (twin/random).
ENDO2_PAIRS = os.path.join(ROOT, "analysis_data", "hPSC_2timepoint_endo_20261024", "pca_distance_twins_vs_random", "pca_distance_pairs.csv.gz")
# x-axis label of every panel ("\n" = line break; the citations go in the figure legend)
LABELS = {
    # "FM01": "Melanoma\ncell line\n(vemura-\nfenib)",     # [2026-11-25 user: melanoma + vemurafenib-treated / untreated]
    # "FM06": "Melanoma\ncell line\n(untreated)",
    "FM01": "Melanoma\n(vemura-\nfenib-\ntreated)",
    "FM06": "Melanoma\n(untreated)",
    "Watermelon naive": "Breast\ncancer\ncell line",
    "hPSC T0": "hPSC\n(day 0)",
    "hPSC endoderm biased 10h": "hPSC\nEndoderm\nbiased\n(10 h)",
    "LARRY day 2": "Mouse\nLSK+\n(day 2)",
    "CellTag3 day 2": "Mouse\nLSK+\n(day 2.5)",
    "DTT mouse exp1": "Mouse\nembryo\n(E13.5)",
    "PeTrace E9.5": "Mouse\nembryo\n(E9.5)",
    "Michaels T1": "T-cell\nprogeni-\ntors",
    "SpaceBar section 2": "Melanoma\nxenograft",
}

# lineage tracing technology of each dataset (shown below the dataset label)
TECHNOLOGY = {"FM01": "FateMap", "FM06": "FateMap", "Watermelon naive": "Watermelon", "hPSC T0": "FateMap", "LARRY day 2": "LARRY",
              "hPSC endoderm biased 10h": "FateMap",
              "CellTag3 day 2": "CellTag", "DTT mouse exp1": "DTT", "PeTrace E9.5": "PeTrace", "Michaels T1": "LARRY", "SpaceBar section 2": "SpaceBar"}

def merged_watermelon(pca_dir):
    """Watermelon naive with both replicates as one sample -> (summary dict, pair-level DataFrame)."""
    z = np.load(f"{pca_dir}/Watermelon_naive_pca5k.npz", allow_pickle=True)
    cells, pcs = z["cells"].astype(str), z["pca"].astype(np.float32)
    clones = pdist.meta("Watermelon_naive").reindex(cells)["clone"].astype(object).to_numpy()
    pdist.KE = max(5, int(json.load(open(f"{pca_dir}/summary_Watermelon_naive.json"))["elbow_pc"]))   # only feeds the secondary elbow-K column
    return pdist.group_stats(pcs, pcs.shape[1], np.arange(len(cells)), clones, "ALL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", default=os.path.join(FIGURE, "analysis_data", "transcriptomic_distance_analysis"))
    ap.add_argument("--plot-data-dir", default=os.path.join(FIGURE, "plot_data"))
    a = ap.parse_args()
    pca_dir, pd_dir = f"{a.analysis_dir}/pca5k", f"{a.analysis_dir}/pair_distance"
    os.makedirs(a.plot_data_dir, exist_ok=True)

    pair_rows, panel_rows = [], []
    for title, dataset, sample in PANELS:
        if dataset == "hPSC_2timepoint_endo_20261024":   # all clonal pairs used (below the 20,000-pair cap)
            pairs = pd.read_csv(ENDO2_PAIRS)
            # [2026-11-24 replaced] pairs = pairs[pairs["panel"] == sample].copy()
            pairs = pairs[pairs["timepoint"] == sample].copy()
            pairs["pair_type"] = pairs["pair_type"].replace({"twin": "clonal"})     # twin pair = clonal pair of this figure
            n_clonal = int((pairs["pair_type"] == "clonal").sum())
            summary = dict(n_pairs_used=n_clonal, n_clonal_pairs_available=n_clonal)
        elif sample == "MERGE":
            summary, pairs = merged_watermelon(pca_dir)
            pairs = pairs.copy()
        else:
            table = pd.read_csv(f"{pd_dir}/{dataset}_pair_distances.csv.gz", keep_default_na=False)
            pairs = table[(table["sample"] == sample) & (table["celltype"] == "ALL")].copy()
            summary = pd.read_csv(f"{pd_dir}/{dataset}_pair_distance_summary.csv", keep_default_na=False)
            summary = summary[(summary["sample"] == sample) & (summary["celltype"] == "ALL")].iloc[0].to_dict()
        median_clonal = pairs.loc[pairs["pair_type"] == "clonal", "dist_K"].median()
        pairs["dist_norm"] = pairs["dist_K"] / median_clonal            # median clonal pair = 1
        pairs["panel"] = title
        pair_rows.append(pairs[["panel", "pair_type", "dist_K", "dist_norm"]])
        clonal = pairs.loc[pairs["pair_type"] == "clonal", "dist_norm"]
        random = pairs.loc[pairs["pair_type"] == "random", "dist_norm"]
        panel_rows.append(dict(panel=title, dataset=dataset, sample=sample, label=LABELS[title], technology=TECHNOLOGY[title],
                               n_pairs_used=int(summary["n_pairs_used"]), n_clonal_pairs_available=int(summary["n_clonal_pairs_available"]),
                               n_pairs_plotted=int(len(clonal)),
                               median_clonal_dist_K=float(median_clonal),
                               p_value_mannwhitney_two_sided=float(mannwhitneyu(clonal, random, alternative="two-sided").pvalue)))
        print(f"{title}: {len(clonal):,} clonal / {len(random):,} random pairs plotted", flush=True)

    pd.concat(pair_rows).to_csv(f"{a.plot_data_dir}/transcriptomic_distance_pairs.csv.gz", index=False)
    pd.DataFrame(panel_rows).to_csv(f"{a.plot_data_dir}/transcriptomic_distance_panels.csv", index=False)
    print("wrote", a.plot_data_dir)
