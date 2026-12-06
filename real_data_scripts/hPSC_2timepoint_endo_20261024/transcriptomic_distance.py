"""Transcriptomic distance, clonal vs random pairs, for hPSC_2timepoint_endo_20261024 (T0, T15, and T0-T15 cross pairs). NOT FINAL.
Recipe of Figure 5 (pca5k.py + pair_distance.py): raw counts -> normalize_total(1e4) -> log1p -> HVG 5000 (seurat) -> scale(10) -> PCA 50 (arpack, seed 0)
on all cells of both time points; Euclidean distance over all 50 PCs; only clone-labelled cells (clone_c5).
  within T: clonal = two cells of one clone at T; random = two cells at T from different clones (same number of pairs)
  across  : clonal = one T0 and one T15 cell of the same clone; random = one T0 and one T15 cell of different clones
Every pair is used (all groups are below the 20,000-pair cap); distances divided by the group's median clonal distance (dist_norm).
usage: transcriptomic_distance.py [OUT]   (default analysis_data/hPSC_2timepoint_endo_20261024; ENDO2_TEST=1 = every 6th cell, for a login-node test)
Output: OUT/endo2_pca5k.npz, OUT/plot_data/transcriptomic_distance_pairs.csv.gz, OUT/plot_data/transcriptomic_distance_panels.csv"""
import sys, os
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import mannwhitneyu
sys.path.insert(0, "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/analysis_code/covariance_decomposition")
from real_data_units import read_h5_group, read_h5_csr, clone_strings

H5 = "/home/gzu5140/TwINFER_KA/finalized_data/hPSC_2timepoint_endo_20261024/endo2_counts_mito20_min200genes.h5ad"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hPSC_2timepoint_endo_20261024"
os.makedirs(f"{OUT}/plot_data", exist_ok=True)
rng = np.random.default_rng(0)

obs, var = read_h5_group(H5, "obs"), read_h5_group(H5, "var")
if os.environ.get("ENDO2_TEST"):                    # local test only (login-node memory): every 6th cell, read row by row from the file
    import h5py, scipy.sparse as sp
    keep = np.arange(0, len(obs), 6)
    with h5py.File(H5, "r") as f:
        ptr = f["X/indptr"][:]; d, ix = f["X/data"], f["X/indices"]
        parts = [(d[ptr[i]:ptr[i + 1]], ix[ptr[i]:ptr[i + 1]]) for i in keep]
    X = sp.csr_matrix((np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                       np.r_[0, np.cumsum([len(p[0]) for p in parts])]), shape=(len(keep), len(var))).astype(np.float32)
    obs = obs.iloc[keep]
else:
    X = read_h5_csr(H5).astype(np.float32)
assert np.allclose(X.data[:5_000_000], np.round(X.data[:5_000_000])), "X is not integer counts"
a = sc.AnnData(X); a.var_names = pd.Index(var.index).astype(str); a.var_names_make_unique(); a.obs_names = obs.index.astype(str)
sc.pp.filter_genes(a, min_cells=1); sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, n_top_genes=5000, flavor="seurat")
b = a[:, a.var["highly_variable"]].copy(); sc.pp.scale(b, max_value=10)
sc.tl.pca(b, n_comps=50, svd_solver="arpack", random_state=0)
P = b.obsm["X_pca"]
np.savez_compressed(f"{OUT}/endo2_pca5k.npz", pca=P.astype(np.float32), variance_ratio=b.uns["pca"]["variance_ratio"], cells=np.array(obs.index))

clone = clone_strings(obs["clone_c5"]); tp = obs["timepoint"].astype(str).to_numpy()
lab = clone != ""
dist = lambda i, j: np.linalg.norm(P[i] - P[j], axis=1)

def random_between(A, B, n):
    """n pairs (one cell of A, one of B; distinct cells) from different clones."""
    I, J = [], []
    while sum(map(len, I)) < n:
        i, j = rng.choice(A, 2 * n), rng.choice(B, 2 * n)
        ok = (i != j) & (clone[i] != clone[j]); I.append(i[ok]); J.append(j[ok])
    return np.concatenate(I)[:n], np.concatenate(J)[:n]

pairs, panels = [], []
def add(panel, label, I, J, Ri, Rj, n_clones):
    c, r = dist(I, J), dist(Ri, Rj); mc = np.median(c)
    p = mannwhitneyu(c, r, alternative="two-sided").pvalue
    pairs.append(pd.DataFrame({"panel": panel, "pair_type": ["clonal"] * len(c) + ["random"] * len(r), "dist_K": np.r_[c, r], "dist_norm": np.r_[c, r] / mc}))
    panels.append(dict(panel=panel, label=label, technology="FateMap", n_clones=n_clones, n_pairs_plotted=len(c), median_dist_clonal=mc,
                       median_dist_random=np.median(r), ratio_random_over_clonal=np.median(r) / mc,
                       auc_clonal_closer=1 - mannwhitneyu(c, r, alternative="less").statistic / (len(c) * len(r)), p_value_mannwhitney_two_sided=p))

for t in ["T0", "T15"]:
    idx = np.flatnonzero(lab & (tp == t))
    I, J, k = [], [], 0
    for _, g in pd.Series(idx).groupby(clone[idx]):
        g = g.to_numpy()
        if len(g) >= 2:
            u, v = np.triu_indices(len(g), 1); I.append(g[u]); J.append(g[v]); k += 1
    I, J = np.concatenate(I), np.concatenate(J)
    add(t, t, I, J, *random_between(idx, idx, len(I)), k)

A, B = np.flatnonzero(lab & (tp == "T0")), np.flatnonzero(lab & (tp == "T15"))
shared = np.intersect1d(clone[A], clone[B])
I = []; J = []
for cl in shared:
    a_, b_ = A[clone[A] == cl], B[clone[B] == cl]
    I.append(np.repeat(a_, len(b_))); J.append(np.tile(b_, len(a_)))
I, J = np.concatenate(I), np.concatenate(J)
add("T0_T15", "T0 vs T15\n(cross time)", I, J, *random_between(A, B, len(I)), len(shared))

pd.concat(pairs).to_csv(f"{OUT}/plot_data/transcriptomic_distance_pairs.csv.gz", index=False)
pan = pd.DataFrame(panels); pan.to_csv(f"{OUT}/plot_data/transcriptomic_distance_panels.csv", index=False)
print(pan.to_string(index=False))
