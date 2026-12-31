#!/usr/bin/env python3
"""PCA distance between clonal pairs vs random pairs, per sample and per (sample, cell type).

Figure: transcriptomic distance (Figure 4). Paths: TWINFER_PROJECT_ROOT (required); QCV_FIN / QCV_OUT: other input / output folder.

usage: distance_of_clonal_and_random_pairs.py <dataset> [<dataset> ...] | combine
Input : <OUT>/pca5k/<dataset>_pca5k.npz (from pca_on_top_5000_variable_genes.py: top-5000-HVG PCA, 50 PCs) + clone / sample / cell-type labels (META below).
Output: <OUT>/pair_distance/<dataset>_pair_distance_summary.csv   one row per (sample, cell type or ALL)
        <OUT>/pair_distance/<dataset>_pair_distances.csv.gz       pair-level distances (capped per group)
        <OUT>/pair_distance/pair_distance_<dataset>_samples.png / _celltypes.png

Definitions
  * Euclidean distance in PCA space over ALL 50 PCs; the distance over the
    first K_elbow PCs (elbow of the variance curve) is kept as a secondary column (*_elbowK).
  * clonal pair  = two distinct cells of the same clone within the same sample. Only cells carrying a clone label are used.
  * random pair  = two distinct cells of the same sample drawn from DIFFERENT clones (same clone-labelled population, so the
    baseline has the same cell mix as the clonal pairs); as many random pairs as clonal pairs.
  * DNA Typewriter and PEtracer have no clone labels but dated lineage trees. The same rule is used for both:
      clonal (sister) pair = two cells that are the only two children of one node of the tree, the node dated at most MAX_DAYS_SINCE_SPLIT days
      before the embryo was collected. The two cells can have different cell types, as in the clonal pairs of the other datasets;
      random pair = two cells of different sister pairs from the same embryo, whatever their cell types. DNA Typewriter: one embryo, sequenced in two
      experiments (exp1 and exp2 in the cell names), so the two cells of a pair can come from different experiments.
  * cell-type level: both cells must have that cell type. Clonal pairs whose two cells differ in cell type (heterotypic) are
    ignored; random pairs are drawn from the same cell type of the same sample.
  * normalized version: every distance of a group (sample / sample x cell type) is divided by that group's median clonal-pair
    distance (all PCs), so median clonal = 1; saved as column dist_norm and as *_normalized plots for merging across experiments.
  * at most CAP clonal pairs per group, chosen so that every clone is represented before any clone contributes a second pair (round robin over
    clones: each clone gets min(its pairs, q) pairs, q the same for all clones, the remainder spread over randomly chosen clones; pairs within a clone
    at random). Sister pairs of a tree: CAP pairs at random. AUC = P(clonal distance < random distance).
"""
# %% Imports
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_final_datasets import FIN, OUT, read_h5ad_obs_var

# %% Settings
PCA_DIR = f"{OUT}/pca5k"
PD_DIR = f"{OUT}/pair_distance"
CAP = 20_000          # max clonal pairs per group (clone-balanced, see balanced_counts)
KEEP = 20_000         # pair-level rows saved per group and pair type
MIN_PAIRS = 20        # min homotypic clonal pairs for a (sample, cell type) group
COLLECTION_DAY = {"mouse_embryo_DTT": 13.5, "mouse_embryo_PEtracer_E9.5": 9.5}      # datasets with a dated lineage tree: embryonic day of collection
MAX_DAYS_SINCE_SPLIT = 1.0
MAX_PANELS = 24       # cell-type panels per plot (all are in the table)
SEED = 0              # the random numbers restart from this seed for every group (sample x cell type), so a group does not depend on the others
rng = np.random.default_rng(SEED)


# %% Functions
# ----------------------------------------------------------------------------- labels
def _qc(ds_dir):
    """Observation table (obs_metadata.csv) of the QC-filtered folder of a dataset."""
    o = pd.read_csv(f"{FIN}/{ds_dir}/qc_filtered/obs_metadata.csv", index_col=0)
    return o


def meta(name):
    """DataFrame indexed by cell id with columns sample, clone, celltype (celltype may be NaN everywhere)."""
    if name in ("melanoma_treated_FM01", "melanoma_untreated_FM06"):
        o = _qc(name)
        return pd.DataFrame({"sample": name, "clone": o["fatemap_clone_singletcode"], "celltype": np.nan}, index=o.index)      # replicates A and B = one sample
    if name.startswith("breast_cancer_Watermelon_"):
        o = _qc(name)
        return pd.DataFrame({"sample": o["sample"], "clone": o["fatemap_clone_singletcode"], "celltype": np.nan}, index=o.index)
    if name == "mouse_LSK_LARRY":
        o = pd.read_csv(f"{FIN}/mouse_LSK_LARRY/filtered/obs_metadata.csv", index_col=0)
        # all libraries of a day are one sample (LSK_d2_1..3 -> day2, LSK_d4_* -> day4, LSK_d6_* -> day6); clone = barcode string, shared across libraries
        day = o["library"].astype(str).str.extract(r"_d(\d+)_")[0].map(lambda d: f"day{d}")
        return pd.DataFrame({"sample": day.to_numpy(), "clone": o["larry_clone_singletcode"].astype(str).to_numpy(), "celltype": np.nan}, index=o.index)
    if name == "t_cell_Michaels":
        c = pd.read_csv(f"{FIN}/t_cell_Michaels/cell_to_clone.csv")
        ids = [f"{s}|{b}-1" for s, b in zip(c["sample"], c["cell_barcode"])]
        lab = pd.Series(c["clone_id"].astype(str).to_numpy(), index=ids)
        z = np.load(f"{PCA_DIR}/t_cell_Michaels_pca5k.npz", allow_pickle=True)
        cells = pd.Index(z["cells"].astype(str))
        return pd.DataFrame({"sample": [x.split("|")[0] for x in cells], "clone": lab.reindex(cells).to_numpy(), "celltype": np.nan}, index=cells)
    if name == "mouse_LSK_CellTag":
        o, _ = read_h5ad_obs_var(f"{FIN}/mouse_LSK_CellTag/celltag_clones_repaired_nopad.h5ad")
        return pd.DataFrame({"sample": "day" + o["Time point"].astype(str), "clone": o["repaired_clone"].astype(float),
                             "celltype": o["Cell type annotation"].astype(str)}, index=o.index)
    if name == "melanoma_xenograft_SpaceBar":
        fr = []
        for i in range(1, 6):
            o = pd.read_csv(f"{FIN}/melanoma_xenograft_SpaceBar/Section{i}_cell_by_gene_clustered.csv", usecols=["object_id", "bc_cluster"], index_col="object_id")
            fr.append(pd.DataFrame({"sample": f"Section{i}", "clone": o["bc_cluster"].astype(float).to_numpy(), "celltype": np.nan},
                                   index=[f"Section{i}:{c}" for c in o.index]))
        return pd.concat(fr)
    raise KeyError(name)


# ----------------------------------------------------------------------------- pair sampling
def balanced_counts(sizes, cap):
    """How many items to take from each group: every group gets min(size, q) with q as large as possible such that the total stays <= cap;
    the remaining items go, one each, to randomly chosen groups that still have items left. So every group is represented before any group
    contributes a second item. sizes: number of items (e.g. within-clone pairs) per group."""
    sizes = np.asarray(sizes, dtype=np.int64)
    if sizes.sum() <= cap:
        return sizes.copy()
    if len(sizes) >= cap:                                   # more groups than items wanted: one item from cap random groups
        take = np.zeros(len(sizes), np.int64); take[rng.choice(len(sizes), size=cap, replace=False)] = 1
        return take
    lo, hi = 0, int(sizes.max())
    while lo < hi:                                          # largest q with sum(min(size, q)) <= cap
        mid = (lo + hi + 1) // 2
        if np.minimum(sizes, mid).sum() <= cap:
            lo = mid
        else:
            hi = mid - 1
    take = np.minimum(sizes, lo)
    left = cap - int(take.sum())
    can = np.flatnonzero(sizes > take)
    if left > 0:
        take[rng.choice(can, size=left, replace=False)] += 1
    return take


def pairs_of_clone(x, k):
    """k distinct random pairs (i < j) among the cells x of one clone."""
    n = len(x)
    if k >= n * (n - 1) // 2 or n * (n - 1) // 2 <= 50_000:
        a, b = np.triu_indices(n, 1)
        sel = rng.choice(len(a), size=k, replace=False) if k < len(a) else np.arange(len(a))
        return x[a[sel]], x[b[sel]]
    seen = set()
    while len(seen) < k:                                    # large clone, few pairs: draw until k distinct pairs
        a, b = rng.integers(0, n, size=2)
        if a != b:
            seen.add((min(a, b), max(a, b)))
    a, b = np.array(sorted(seen)).T
    return x[a], x[b]


def clonal_pairs(clones, cap):
    """clones: array of clone ids (one per cell, NaN/None = unlabeled) -> (i, j) index arrays of clonal pairs (capped)."""
    s = pd.Series(np.arange(len(clones)))
    g = [v.to_numpy() for _, v in s.groupby(pd.Series(clones).astype(str)) if len(v) >= 2]
    g = [x for x in g]
    if not g:
        return np.array([], int), np.array([], int), 0, 0
    npairs = np.array([len(x) * (len(x) - 1) // 2 for x in g], dtype=float)
    total = int(npairs.sum())
    if total <= cap:
        I, J = [], []
        for x in g:
            a, b = np.triu_indices(len(x), 1)
            I.append(x[a]); J.append(x[b])
        return np.concatenate(I), np.concatenate(J), total, len(g)
    take = balanced_counts(npairs.astype(np.int64), cap)
    I, J = [], []
    for x, k in zip(g, take):
        if k:
            a, b = pairs_of_clone(x, int(k)); I.append(a); J.append(b)
    I, J = np.concatenate(I), np.concatenate(J)
    order = rng.permutation(len(I))                         # no clone order in the output
    return I[order], J[order], total, len(g)


def random_pairs(clones, n):
    """n pairs of distinct cells from different clones."""
    clones = np.asarray(pd.Series(clones).astype(str))
    N = len(clones)
    I, J = [], []
    need = n
    for _ in range(50):
        a = rng.integers(0, N, size=need * 2)
        b = rng.integers(0, N, size=need * 2)
        ok = (a != b) & (clones[a] != clones[b])
        I.append(a[ok]); J.append(b[ok])
        if sum(len(x) for x in I) >= n:
            break
    I, J = np.concatenate(I)[:n], np.concatenate(J)[:n]
    return I, J


def auc_less(c, r):
    """Probability that a clonal distance is smaller than a random one (1 - U / (n_c n_r) of the one-sided Mann-Whitney test) and its p-value."""
    u = mannwhitneyu(c, r, alternative="less")
    return 1.0 - u.statistic / (len(c) * len(r)), u.pvalue    # P(clonal < random)


def group_stats(P, K, idx, clones):
    """idx: indices (into P) of the group's cells. -> (summary dict, pair-level DataFrame) or None."""
    global rng
    rng = np.random.default_rng(SEED)
    cl = np.asarray(clones)[idx]
    I, J, total, nclones = clonal_pairs(cl, CAP)
    if len(I) < MIN_PAIRS:
        return None
    n = len(I)
    Ri, Rj = random_pairs(cl, n)
    if len(np.unique(np.asarray(pd.Series(cl).astype(str)))) < 2 or len(Ri) < MIN_PAIRS:
        return None            # no cells from other clones in this group -> no random baseline
    n = min(n, len(Ri))
    I, J = I[:n], J[:n]
    Ri, Rj = Ri[:n], Rj[:n]
    X = P[idx]
    dK = lambda a, b: np.linalg.norm(X[a] - X[b], axis=1)   # primary: all PCs
    dE = lambda a, b: np.linalg.norm(X[a][:, :KE] - X[b][:, :KE], axis=1)
    cK, rK, cE, rE = dK(I, J), dK(Ri, Rj), dE(I, J), dE(Ri, Rj)
    a, p = auc_less(cK, rK)
    a50, p50 = auc_less(cE, rE)
    s = dict(n_cells_with_clone=int(len(idx)), n_clones_ge2=int(nclones), n_clonal_pairs_available=int(total), n_pairs_used=int(n),
             K=int(K), K_elbow=int(KE), median_dist_clonal=float(np.median(cK)), median_dist_random=float(np.median(rK)),
             ratio_clonal_over_random=float(np.median(cK) / np.median(rK)), auc_clonal_closer=float(a), p_mwu_less=float(p),
             median_dist_clonal_elbowK=float(np.median(cE)), median_dist_random_elbowK=float(np.median(rE)),
             auc_clonal_closer_elbowK=float(a50), p_mwu_less_elbowK=float(p50))
    k = min(KEEP, n)
    sel = rng.choice(n, size=k, replace=False)
    mc = float(np.median(cK))
    s["norm_median_random"] = float(np.median(rK) / mc)     # median random distance when median clonal = 1
    pairs = pd.concat([pd.DataFrame({"pair_type": "clonal", "dist_K": cK[sel], "dist_elbowK": cE[sel], "dist_norm": cK[sel] / mc}),
                       pd.DataFrame({"pair_type": "random", "dist_K": rK[sel], "dist_elbowK": rE[sel], "dist_norm": rK[sel] / mc})])
    return s, pairs



# ----------------------------------------------------------------------------- sister pairs from dated lineage trees


def dna_typewriter_sister_pairs():
    """Pairs of cells that are the only two children of one node: cells, cell types, day of the node, embryo. All cells are from one embryo."""
    pairs = pd.read_csv(f"{FIN}/mouse_embryo_DTT/sister_pairs_strict.csv")          # made by preprocessing_code/mouse_embryo_DTT
    return pairs.assign(embryo="E13.5", sample="E13.5")


def petracer_sister_pairs(stage):
    """Pairs of cells that are the only two children of one node: cells, cell types, day of the node, embryo. All embryos of a stage are one sample."""
    import h5py
    tables = []
    for embryo in (f"{stage}-R{i}" for i in (1, 2, 3)):
        path = f"{FIN}/mouse_embryo_PEtracer/{embryo}.h5td"
        cell_type = read_h5ad_obs_var(path)[0]["cell_type"].astype(str)
        with h5py.File(path, "r") as f:
            trees = json.loads(f["obst"][()].decode())
        rows = [(*children, tree["nodes"][node]["time"]) for tree in trees.values() for node, children in tree["edges"].items()
                if len(children) == 2 and all(child in cell_type.index for child in children)]
        del trees
        pairs = pd.DataFrame(rows, columns=["cell_A", "cell_B", "age"])
        tables.append(pairs.assign(celltype_A=pairs["cell_A"].map(cell_type), celltype_B=pairs["cell_B"].map(cell_type), embryo=embryo, sample=stage))
    return pd.concat(tables, ignore_index=True)


def select_sister_pairs(pairs, collection_day):
    """The sister pairs that split at most MAX_DAYS_SINCE_SPLIT days before collection, whatever the cell types of the two cells."""
    kept = pairs[pairs["age"] >= collection_day - MAX_DAYS_SINCE_SPLIT].reset_index(drop=True)
    print(f"sister pairs: {len(pairs):,}; split within {MAX_DAYS_SINCE_SPLIT:g} day(s) of collection: {len(kept):,}; of these with one cell type: "
          f"{(kept['celltype_A'] == kept['celltype_B']).sum():,}", flush=True)
    return kept


def pairs_of_one_cell_type(pairs):
    """The pairs whose two cells have the same cell type (column celltype), in groups (embryo x cell type) of at least MIN_PAIRS pairs."""
    kept = pairs[pairs["celltype_A"] == pairs["celltype_B"]].rename(columns={"celltype_A": "celltype"})
    return kept[kept.groupby(["embryo", "celltype"])["cell_A"].transform("size") >= MIN_PAIRS]


def random_pairs_of_embryo(pairs, used):
    """For every pair in ``used`` (row numbers of ``pairs``) one random pair: two cells of different sister pairs of the same embryo.
    Returns two arrays of row numbers of the PCA."""
    first, second = np.empty(len(used), int), np.empty(len(used), int)
    group = pairs.groupby("embryo").ngroup().to_numpy()
    for g in np.unique(group[used]):
        members, slots = np.flatnonzero(group == g), np.flatnonzero(group[used] == g)
        a = rng.integers(0, len(members), size=len(slots))
        b = (a + rng.integers(1, len(members), size=len(slots))) % len(members)            # never the same sister pair
        cells = pairs[["i", "j"]].to_numpy()[members]
        first[slots], second[slots] = (cells[m, rng.integers(0, 2, size=len(slots))] for m in (a, b))
    return first, second


def sister_pair_stats(P, pairs, name, sample, cell_type):
    """Distances of sister pairs and of their random pairs: summary row and pair table."""
    global rng
    rng = np.random.default_rng(SEED)
    used = np.arange(len(pairs)) if len(pairs) <= CAP else np.sort(rng.choice(len(pairs), size=CAP, replace=False))
    a, b = pairs["i"].to_numpy()[used], pairs["j"].to_numpy()[used]
    c, d = random_pairs_of_embryo(pairs, used)
    (clonal, random), (clonal_elbow, random_elbow) = ([np.linalg.norm(P[x, :k] - P[y, :k], axis=1) for x, y in ((a, b), (c, d))] for k in (P.shape[1], KE))
    auc, p = auc_less(clonal, random)
    auc_elbow, p_elbow = auc_less(clonal_elbow, random_elbow)
    median = float(np.median(clonal))
    row = dict(dataset=name, sample=sample, celltype=cell_type, n_cells_with_clone=2 * len(pairs), n_clones_ge2=len(pairs), n_clonal_pairs_available=len(pairs),
               n_pairs_used=len(used), K=P.shape[1], K_elbow=KE, median_dist_clonal=median, median_dist_random=float(np.median(random)),
               ratio_clonal_over_random=float(median / np.median(random)), auc_clonal_closer=float(auc), p_mwu_less=float(p),
               median_dist_clonal_elbowK=float(np.median(clonal_elbow)), median_dist_random_elbowK=float(np.median(random_elbow)),
               auc_clonal_closer_elbowK=float(auc_elbow), p_mwu_less_elbowK=float(p_elbow),
               note="clonal pair = sister pair of the lineage tree; random pair = cells of different sister pairs of the same embryo",
               norm_median_random=float(np.median(random) / median))
    table = pd.concat([pd.DataFrame({"pair_type": kind, "dist_K": x, "dist_elbowK": y, "dist_norm": x / median})
                       for kind, x, y in (("clonal", clonal, clonal_elbow), ("random", random, random_elbow))])
    return row, table.assign(dataset=name, sample=sample, celltype=cell_type)


def analyse_sister_pairs(name, cells, P):
    """Sister pairs against random pairs: all pairs together (ALL), and per cell type the pairs with two cells of that type; returns the summary rows and the pair tables."""
    pairs = dna_typewriter_sister_pairs() if name == "mouse_embryo_DTT" else petracer_sister_pairs(name[len("mouse_embryo_PEtracer_"):])
    pairs = select_sister_pairs(pairs, COLLECTION_DAY[name])
    index = pd.Index(cells)
    pairs["i"], pairs["j"] = index.get_indexer(pairs["cell_A"]), index.get_indexer(pairs["cell_B"])
    assert (pairs[["i", "j"]] >= 0).all(axis=None), "a cell of a sister pair is not in the PCA"
    results = []
    for sample, of_sample in pairs.groupby("sample"):
        for cell_type, chosen in [("ALL", of_sample), *pairs_of_one_cell_type(of_sample).groupby("celltype")]:
            results.append(sister_pair_stats(P, chosen.reset_index(drop=True), name, sample, cell_type))
    return [row for row, _ in results], [table for _, table in results]


# ----------------------------------------------------------------------------- run
def analyse(name):
    """Pair distances of one dataset from its PCA: clonal (clone-balanced) against random pairs per sample and cell type, with the median, AUC and test; writes the summary and the pair tables."""
    z = np.load(f"{PCA_DIR}/{name}_pca5k.npz", allow_pickle=True)
    cells, P = z["cells"].astype(str), z["pca"].astype(np.float32)
    global KE
    KE = max(5, int(json.load(open(f"{PCA_DIR}/summary_{name}.json"))["elbow_pc"]))   # secondary distance only
    K = P.shape[1]                                                                      # primary: all PCs
    rows, pair_frames = [], []
    if name in COLLECTION_DAY:
        rows, pair_frames = analyse_sister_pairs(name, cells, P)
    else:
        m = meta(name).reindex(cells)
        assert m["sample"].notna().all(), f"{name}: {m['sample'].isna().sum()} PCA cells without metadata"
        has_ct = m["celltype"].notna().any()
        lab = m["clone"].astype(object).where(m["clone"].notna(), None)
        for s_ in pd.unique(m["sample"]):
            ins = np.flatnonzero((m["sample"] == s_).to_numpy() & lab.notna().to_numpy())
            if len(ins) < 2:
                continue
            res = group_stats(P, K, ins, lab.to_numpy())
            if res:
                rows.append(dict(dataset=name, sample=s_, celltype="ALL", **res[0], note=""))
                pair_frames.append(res[1].assign(dataset=name, sample=s_, celltype="ALL"))
            if has_ct:
                for ct in pd.unique(m["celltype"].iloc[ins]):
                    sub = ins[(m["celltype"].iloc[ins] == ct).to_numpy()]
                    res = group_stats(P, K, sub, lab.to_numpy())    # homotypic pairs only (both cells of this cell type)
                    if res:
                        rows.append(dict(dataset=name, sample=s_, celltype=ct, **res[0], note="homotypic pairs only"))
                        pair_frames.append(res[1].assign(dataset=name, sample=s_, celltype=ct))
    os.makedirs(PD_DIR, exist_ok=True)
    if not rows:
        print(f"[{name}] no group with >= {MIN_PAIRS} clonal pairs", flush=True)
        return
    S = pd.DataFrame(rows)
    S.to_csv(f"{PD_DIR}/.{name}_s.tmp.csv", index=False)
    os.replace(f"{PD_DIR}/.{name}_s.tmp.csv", f"{PD_DIR}/{name}_pair_distance_summary.csv")
    pd.concat(pair_frames).to_csv(f"{PD_DIR}/{name}_pair_distances.csv.gz", index=False)
    plot(name, S, pd.concat(pair_frames))
    print(f"[{name}] {len(S)} groups -> {PD_DIR}", flush=True)


# ----------------------------------------------------------------------------- plots (clonal vs random pairs)
sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4)))      # the repository root, for paper_analysis.plot_helpers
from paper_analysis.plot_helpers import figure_style as fs
import seaborn as sns

fs.register_arial(("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": [fs.text_font()], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "axes.titlesize": 16,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
YLAB = "Transcriptomic distance [a.u.]"
YLAB_NORM = "Transcriptomic distance\n(median clonal pair = 1)"
PALETTE = {"clonal pairs": "lightgray", "random pairs": "gray"}


def get_significance_symbol(pval):
    """Significance label of a p-value: ns above 0.05, then *, **, *** and ****."""
    if pval > 0.05:
        return "ns"
    elif pval <= 0.0001:
        return "****"
    elif pval <= 0.001:
        return "***"
    elif pval <= 0.01:
        return "**"
    return "*"


def add_stat_annotation(ax, label, ymax, y_offset=0.05):
    """significance bracket above the two boxes"""
    h = ymax * (1 + y_offset)
    ax.plot([0, 0, 1, 1], [h, h * 1.05, h * 1.05, h], lw=1.5, color="black", clip_on=False)
    ax.text(0.5, h * 1.07, label, ha="center", va="bottom", fontsize=12, clip_on=False)


def _panel(ax, d, title, ylim_top, col="dist_K", ylab=None):
    """d: DataFrame with columns dist, pair_type ('clonal'/'random')"""
    d = d.assign(pair_type=d["pair_type"].map({"clonal": "clonal pairs", "random": "random pairs"}), **{YLAB: d[col]})
    sns.boxplot(data=d, x="pair_type", y=YLAB, hue="pair_type", order=list(PALETTE), hue_order=list(PALETTE), palette=PALETTE,
                showfliers=False, ax=ax)     # outlier points hidden: they overlapped the significance bracket (stats use all pairs)
    sns.despine(right=True, top=True, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel(ylab or YLAB)
    c, r = d[d["pair_type"] == "clonal pairs"][YLAB], d[d["pair_type"] == "random pairs"][YLAB]
    _, p = mannwhitneyu(c, r, alternative="two-sided")
    ax.set_ylim(0, ylim_top)
    add_stat_annotation(ax, get_significance_symbol(p), ylim_top / 1.25)
    ax.set_title(title, pad=30, fontsize=14)
    return p


def _save(fig, stem):
    """Save ``fig`` as PDF, SVG and PNG with the stem ``stem`` and close it."""
    for ext in ("pdf", "svg"):
        fig.savefig(f"{stem}.{ext}", format=ext, bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    fig.savefig(f"{stem}.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _grid(n, ncol_max=4, w=4.6, h=6.0):
    """Grid of ``n`` panels (at most ``ncol_max`` columns) with a shared y axis; returns the figure, the flat axes and the number of rows."""
    ncol = min(n, ncol_max)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), sharey=True, squeeze=False)
    return fig, axes.ravel(), nrow


def _legend(fig):
    """Figure legend with the colours of the pair types."""
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.8) for c in PALETTE.values()]
    fig.legend(handles, list(PALETTE), loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False)


def _ytop(parts, col="dist_K"):
    """shared y limit: highest upper whisker (Q3 + 1.5 IQR, capped at the max) over all boxes, +25% headroom for the bracket."""
    top = 0.0
    for p in parts:
        for _, g in p.groupby("pair_type"):
            q1, q3 = np.percentile(g[col], [25, 75])
            top = max(top, min(q3 + 1.5 * (q3 - q1), g[col].max()))
    return float(top) * 1.25


def plot(name, S, pairs):
    """raw version (distance in PCA units) and a normalized version (distance / median clonal-pair distance of the group)."""
    for col, ylab, suf in (("dist_K", None, ""), ("dist_norm", YLAB_NORM, "_normalized")):
        samp = S[S["celltype"] == "ALL"]
        if len(samp):
            fig, axes, nrow = _grid(len(samp))
            parts = [pairs[(pairs["sample"] == r.sample) & (pairs["celltype"] == "ALL")] for r in samp.itertuples()]
            top = _ytop(parts, col)
            for ax, r, d in zip(axes, samp.itertuples(), parts):
                _panel(ax, d, f"{r.sample}\n{r.n_pairs_used:,} pairs", top, col, ylab)
            for ax in axes[len(samp):]:
                ax.axis("off")
            _legend(fig)
            plt.tight_layout(rect=[0, 0, 1, 0.9 if nrow == 1 else 0.94])
            _save(fig, f"{PD_DIR}/pair_distance_{name}_samples{suf}")
        ct = S[S["celltype"] != "ALL"]
        for s in pd.unique(ct["sample"]):
            sub = ct[ct["sample"] == s].sort_values("n_pairs_used", ascending=False)
            n_all = len(sub)
            sub = sub.head(MAX_PANELS)
            big = len(sub) > 12
            fig, axes, nrow = _grid(len(sub), ncol_max=6 if big else 4, w=3.4 if big else 4.2, h=5.0 if big else 6.0)
            parts = [pairs[(pairs["sample"] == s) & (pairs["celltype"] == r.celltype)] for r in sub.itertuples()]
            top = _ytop(parts, col)
            for ax, r, d in zip(axes, sub.itertuples(), parts):
                lab = r.celltype if len(r.celltype) < 26 else r.celltype[:24] + "…"
                _panel(ax, d, f"{lab}\n{r.n_pairs_used:,} pairs", top, col, ylab)
            for ax in axes[len(sub):]:
                ax.axis("off")
            _legend(fig)
            more = f" - {len(sub)} of {n_all} cell types with most pairs shown (all in CSV)" if n_all > MAX_PANELS else ""
            fig.suptitle(f"{name} / {s}: same-cell-type pairs (heterotypic clonal pairs ignored){more}", y=0.995, fontsize=14)
            plt.tight_layout(rect=[0, 0, 1, 0.86 if nrow == 1 else 0.92])
            _save(fig, f"{PD_DIR}/pair_distance_{name}_{s}_celltypes{suf}".replace(" ", "_"))


def replot(name):
    """redraw the plots of one dataset from its saved CSVs (no recomputation)"""
    S = pd.read_csv(f"{PD_DIR}/{name}_pair_distance_summary.csv", keep_default_na=False)
    pairs = pd.read_csv(f"{PD_DIR}/{name}_pair_distances.csv.gz", keep_default_na=False)
    S["n_pairs_used"] = S["n_pairs_used"].astype(int)
    plot(name, S, pairs)
    print(f"[{name}] replotted", flush=True)


def combine():
    """Combine the per-dataset summaries into ALL_datasets_pair_distance_summary.csv."""
    fr = [pd.read_csv(f"{PD_DIR}/{f}") for f in sorted(os.listdir(PD_DIR)) if f.endswith("_pair_distance_summary.csv") and not f.startswith("ALL")]
    if fr:
        pd.concat(fr).to_csv(f"{PD_DIR}/.ALL_tmp.csv", index=False)
        os.replace(f"{PD_DIR}/.ALL_tmp.csv", f"{PD_DIR}/ALL_datasets_pair_distance_summary.csv")
        print(f"combined {len(fr)} datasets", flush=True)


# %% Main
if __name__ == "__main__":
    a = sys.argv[1:]
    skip_combine = "--no-combine" in a          # parallel runs: combine once at the end
    a = [x for x in a if x != "--no-combine"]
    if a and a[0] == "replot":
        for n in a[1:]:
            replot(n)
    elif a == ["combine"]:
        combine()
    else:
        for n in a:
            analyse(n)
        if not skip_combine:
            combine()
