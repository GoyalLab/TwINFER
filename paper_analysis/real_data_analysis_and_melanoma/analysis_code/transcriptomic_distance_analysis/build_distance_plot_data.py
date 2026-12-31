#!/usr/bin/env python3
"""Collect the pair distances of the Figure 4 panels into the plot data of the transcriptomic distance figure.

Figure   : real_data_analysis_and_melanoma (Figure 4), clonal-pair vs random-pair transcriptomic distance, one panel per dataset.
Purpose  : no plotting and no new statistics beyond what the plot shows. For each panel it takes the clonal and the random pairs (with the pair
           cap and sampling seed of distance_of_clonal_and_random_pairs.py), divides every distance by the median clonal-pair distance of that panel
           (so the median clonal pair = 1, column dist_norm) and writes two tables that plot_code/plot_transcriptomic_distance.py reads.
Input    : analysis_data/transcriptomic_distance_analysis/{pca5k/<dataset>_pca5k.npz, pair_distance/<dataset>_pair_distances.csv.gz,
           <dataset>_pair_distance_summary.csv} (made by pca_on_top_5000_variable_genes.py and distance_of_clonal_and_random_pairs.py).
           The Watermelon naive panel merges both replicates into ONE sample, so its pairs are recomputed here from the saved PCA (clonal pairs
           are then also counted across replicates when they share a clone barcode).
Output   : plot_data/transcriptomic_distance_pairs.csv.gz    columns panel, pair_type (clonal / random), dist_K (Euclidean distance over all 50 PCs), dist_norm
           plot_data/transcriptomic_distance_panels.csv      one row per panel: dataset, sample, x-axis label, lineage tracing technology, pairs used / available / plotted,
                                                              median clonal distance, two-sided Mann-Whitney p-value (clonal vs random)
Panels   : melanoma treated / untreated, Watermelon naive, hESC endoderm biased (hESC_endoderm, first time point, 0 h), LARRY day 2, CellTag day 2, DTT E13.5 (sister pairs), PEtracer E9.5 (sister pairs from the tree),
           Michaels T1, SpaceBar section 2 (PANELS below). Pair definitions: clonal pair = two cells of one clone in one sample; DTT and PEtracer have no clone ids
           and use sister pairs of the lineage tree; random pair = two cells of different clones of the same sample (DTT and PEtracer: of different sister pairs of the same embryo). The definitions are in distance_of_clonal_and_random_pairs.py.
Usage    : python3 build_distance_plot_data.py [--analysis-dir DIR] [--plot-data-dir DIR]
Requires : numpy, pandas, scipy (twinfer-code environment); distance_of_clonal_and_random_pairs.py and load_final_datasets.py from this folder.
"""
# %% Imports
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # distance_of_clonal_and_random_pairs.py and load_final_datasets.py live next to this script
import distance_of_clonal_and_random_pairs as pdist

# %% Settings
ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")

PANELS = [  # (panel title, dataset key (FM01 / FM06 = names of the melanoma samples in GEO) of distance_of_clonal_and_random_pairs.py, sample; "MERGE" = both replicates as one sample); order = order in the figure
    ("LARRY day 2", "mouse_LSK_LARRY", "day2"),
    ("melanoma treated", "melanoma_treated_FM01", "melanoma_treated_FM01"),
    ("melanoma untreated", "melanoma_untreated_FM06", "melanoma_untreated_FM06"),
    ("CellTag day 2", "mouse_LSK_CellTag", "day2"),
    ("Watermelon naive", "breast_cancer_Watermelon_naive", "MERGE"),
    ("Michaels T1", "t_cell_Michaels", "T1"),
    ("SpaceBar section 2", "melanoma_xenograft_SpaceBar", "Section2"),
    ("PEtracer E9.5", "mouse_embryo_PEtracer_E9.5", "E9.5"),
    ("DTT E13.5", "mouse_embryo_DTT", "E13.5"),
    ("hESC endoderm biased 0h", "hESC_endoderm", "0 h"),
]
# hESC_endoderm: twin and random pairs of the hESC figure, written by hesc_data_analysis/analysis_code/pca_distance_twins_vs_random.py
# (same recipe: 5k HVG, 50 PCs fit on the 0 h and 15 h cells together, Euclidean; clone-balanced pairs from distance_of_clonal_and_random_pairs.py). Columns timepoint, pair_type (twin/random).
ENDO2_PAIRS = os.path.join(ROOT, "final_figure_data", "hesc_data_analysis", "plot_data", "endo2_pca_distance_pairs.csv.gz")
# x-axis label of every panel ("\n" = line break; the citations go in the figure legend)
LABELS = {
    "melanoma treated": "Melanoma\n(vemura-\nfenib-\ntreated)",
    "melanoma untreated": "Melanoma\n(untreated)",
    "Watermelon naive": "Breast\ncancer\ncell line",
    "hESC endoderm biased 0h": "hESC\nEndoderm\nbiased\n(0 h)",
    "LARRY day 2": "Mouse\nLSK+\n(day 2)",
    "CellTag day 2": "Mouse\nLSK+\n(day 2.5)",
    "DTT E13.5": "Mouse\nembryo\n(E13.5)",
    "PEtracer E9.5": "Mouse\nembryo\n(E9.5)",
    "Michaels T1": "T-cell\nprogeni-\ntors",
    "SpaceBar section 2": "Melanoma\nxenograft",
}

# lineage tracing technology of each dataset (shown below the dataset label)
TECHNOLOGY = {"melanoma treated": "FateMap", "melanoma untreated": "FateMap", "Watermelon naive": "Watermelon", "LARRY day 2": "LARRY",
              "hESC endoderm biased 0h": "FateMap",
              "CellTag day 2": "CellTag", "DTT E13.5": "DTT", "PEtracer E9.5": "PEtracer", "Michaels T1": "LARRY", "SpaceBar section 2": "SpaceBar"}

# %% Functions
def merged_watermelon(pca_dir):
    """Watermelon naive with both replicates as one sample -> (summary dict, pair-level DataFrame)."""
    z = np.load(f"{pca_dir}/breast_cancer_Watermelon_naive_pca5k.npz", allow_pickle=True)
    cells, pcs = z["cells"].astype(str), z["pca"].astype(np.float32)
    clones = pdist.meta("breast_cancer_Watermelon_naive").reindex(cells)["clone"].astype(object).to_numpy()
    pdist.KE = max(5, int(json.load(open(f"{pca_dir}/summary_breast_cancer_Watermelon_naive.json"))["elbow_pc"]))   # only feeds the secondary elbow-K column
    return pdist.group_stats(pcs, pcs.shape[1], np.arange(len(cells)), clones)


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", default=os.path.join(FIGURE, "analysis_data", "transcriptomic_distance_analysis"))
    ap.add_argument("--plot-data-dir", default=os.path.join(FIGURE, "plot_data"))
    a = ap.parse_args()
    pca_dir, pd_dir = f"{a.analysis_dir}/pca5k", f"{a.analysis_dir}/pair_distance"
    os.makedirs(a.plot_data_dir, exist_ok=True)

    pair_rows, panel_rows = [], []
    for title, dataset, sample in PANELS:
        if dataset == "hESC_endoderm":   # all clonal pairs used (below the 20,000-pair cap)
            pairs = pd.read_csv(ENDO2_PAIRS)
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
