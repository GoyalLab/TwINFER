#!/usr/bin/env python3
"""PCA distance of twin (clonal) pairs vs random pairs, two-time-point hESC endoderm, 0 h and 15 h. Writes the plot data of the PCA distance figure.

Figure   : final_plots/hesc_data_analysis/endo2_pca_distance_twins_vs_random_normalized.pdf (and, not final, the _raw one) (plot_code/plot_pca_distance_twins_vs_random.py reads only the csv files written here).
PCA      : inference/pseudotime.py (CP10k -> log1p -> 5,000 highly variable genes (seurat) -> scale(10) -> 50 PCs, fit on all cells of both time points).
           Distance = Euclidean over all 50 PCs.
Clones   : preprocessing/clone_labels.csv (preprocessing_code/call_clones.py), no clone-size cap.
Pairs    : sampling functions of real_data_analysis_and_melanoma, distance_of_clonal_and_random_pairs.py (imported, not copied):
           twin pair   = two cells of one clone at the same time point; clone-balanced, at most 20,000 pairs per time point (all pairs if fewer);
           random pair = two clone-labelled cells of the same time point from different clones; as many as twin pairs.
Versions : not normalized = raw Euclidean distance (dist_K); normalized = distance / median twin distance of that time point (dist_norm).
Test     : two-sided Mann-Whitney, twin vs random; AUC = P(twin distance < random distance).
Inputs   : <root>/final_figure_data/hesc_data_analysis/analysis_data/inference/pca_50.npz, .../preprocessing/clone_labels.csv
Output   : <root>/final_figure_data/hesc_data_analysis/plot_data/endo2_pca_distance_pairs.csv.gz   (timepoint, pair_type, cell_i, cell_j, clone_i, clone_j, dist_K, dist_norm)
           <root>/final_figure_data/hesc_data_analysis/plot_data/endo2_pca_distance_summary.csv     (one row per time point: pairs, medians, AUC, Mann-Whitney p)
Usage    : python3 pca_distance_twins_vs_random.py [OUT_DIR] [PCA_NPZ]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, scipy (twinfer-code environment).      Runtime: about a minute.
"""
# %% Imports
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "real_data_analysis_and_melanoma/analysis_code/transcriptomic_distance_analysis"))
import distance_of_clonal_and_random_pairs as pair_distance                                  # code of real_data_analysis_and_melanoma: clonal_pairs (clone-balanced), random_pairs, CAP, rng

DATA = ROOT / "final_figure_data/hesc_data_analysis"
PCA = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA / "analysis_data/inference/pca_50.npz"
CLONES = DATA / "preprocessing/clone_labels.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hesc_data_analysis/plot_data"
OUT.mkdir(parents=True, exist_ok=True)

z = np.load(PCA, allow_pickle=True)
P, cells = z["pca"].astype(np.float64), z["cells"].astype(str)
C = pd.read_csv(CLONES, keep_default_na=False)
assert (C.cell.values == cells).all(), "clone table and PCA cells differ"
clone, tp = C.clone.to_numpy(), C.timepoint.astype(str).to_numpy()

rows, summ = [], []
for t, name in (("T0", "0 h"), ("T15", "15 h")):
    idx = np.flatnonzero((tp == t) & (clone != ""))            # clone-labelled cells of this time point
    cl = clone[idx]
    I, J, total, nclones = pair_distance.clonal_pairs(cl, pair_distance.CAP)
    Ri, Rj = pair_distance.random_pairs(cl, len(I))
    assert len(Ri) == len(I) and (cl[Ri] != cl[Rj]).all() and (cl[I] == cl[J]).all()
    d = lambda a, b: np.linalg.norm(P[idx[a]] - P[idx[b]], axis=1)
    c, r = d(I, J), d(Ri, Rj)
    mc = np.median(c)
    for kind, a, b, v in (("twin", I, J, c), ("random", Ri, Rj, r)):
        rows.append(pd.DataFrame({"timepoint": name, "pair_type": kind, "cell_i": cells[idx[a]], "cell_j": cells[idx[b]],
                                  "clone_i": cl[a], "clone_j": cl[b], "dist_K": v, "dist_norm": v / mc}))
    summ.append(dict(timepoint=name, n_labelled_cells=len(idx), n_clones_ge2=nclones, n_twin_pairs_available=total, n_pairs_used=len(I),
                     clones_in_sample=len(np.unique(cl[I])), median_twin=mc, median_random=np.median(r), ratio_random_over_twin=np.median(r) / mc,
                     auc_twin_closer=1 - mannwhitneyu(c, r, alternative="less").statistic / (len(c) * len(r)),
                     p_mannwhitney_two_sided=mannwhitneyu(c, r, alternative="two-sided").pvalue))
pairs, summ = pd.concat(rows, ignore_index=True), pd.DataFrame(summ)
pairs.to_csv(OUT / "endo2_pca_distance_pairs.csv.gz", index=False)
summ.to_csv(OUT / "endo2_pca_distance_summary.csv", index=False)
print(summ.to_string(index=False))
