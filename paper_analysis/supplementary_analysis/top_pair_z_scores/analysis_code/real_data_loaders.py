"""Loaders of the real datasets scored in the supplementary top-pair z-score tables (one dataset = one sample /
time point / stage).

Supplementary analysis: top_pair_z_scores (top 100 gene pairs by |z_rho|, |z_rho_s| and |z_rho_Delta| per dataset).
Every loader returns
    X       cells x genes, scipy CSR, float32 (only cells with a clone / sister-group label)
    keys    gene identifiers of the columns (DTT: Ensembl ids; others: the data's gene symbols)
    symbols gene symbols of the columns (DTT: gene_short_name; others = keys)
    clone   clone / sister-group label of every cell (str)
    factor  per-cell factor that turns X into the values scored: 1e4 / library size (CP10k), or None (X used as is)
Values  : CP10k of the counts (library size = all genes of the cell), except SpaceBar (raw counts as is) and
          CellTag3 (stored X is already log1p(CP10k); its ranks are those of CP10k).
Groups  :
    mouse_LSK_LARRY
        larry_clone_singletcode within the day (2, 4, 6)
    mouse_LSK_CellTag
        repaired_clone within the time point (2, 4)
    breast_cancer_Watermelon_naive
        fatemap_clone_singletcode (qc_filtered)
    SpaceBar
        bc_cluster per section (Section<i>:<id>), 5 sections pooled
    mouse_embryo_PEtracer_E9.5
        sister pairs = the only two children of one node of the lineage tree (obst), split at most 1 day before
        collection, R1-R3 pooled
    mouse_embryo_DTT_E13.5
        strict sister pairs, whatever the cell types of the two cells (sister_pairs_strict.csv)
"""

import json
import os
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

ROOT = os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit(
    "TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"
)
FINALIZED = os.path.join(ROOT, "finalized_data")
REAL = os.path.join(ROOT, "real_data")
GENOME = {
    "mouse_LSK_LARRY_d2": "mm10",
    "mouse_LSK_LARRY_d4": "mm10",
    "mouse_LSK_LARRY_d6": "mm10",
    "mouse_LSK_CellTag_d2": "mm10",
    "mouse_LSK_CellTag_d4": "mm10",
    "breast_cancer_Watermelon_naive": "hg38",
    "melanoma_xenograft_SpaceBar": "hg38",
    "mouse_embryo_PEtracer_E9.5": "mm10",
    "mouse_embryo_DTT_E13.5": "mm10",
    "hESC_0h": "hg38",
    "hESC_15h": "hg38",
}


def h5_obs_var(path):
    """obs and var tables of an h5ad / h5td file."""
    with h5py.File(path, "r") as f:
        return ad.io.read_elem(f["obs"]), ad.io.read_elem(f["var"])


def h5_csr(path, rows=None, group="X"):
    """CSR matrix of an h5ad / h5td group; with rows: only those rows (sorted), read in contiguous blocks.
    Returns X or (X, rows)."""
    with h5py.File(path, "r") as f:
        g = f[group]
        shape = tuple(g.attrs["shape"])
        if rows is None:
            return sp.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        ptr = g["indptr"][:]
        rows = np.sort(np.asarray(rows))
        D, I, P = [], [], [0]
        for a in range(0, len(rows), 20000):
            r = rows[a : a + 20000]
            lo, hi = ptr[r[0]], ptr[r[-1] + 1]
            d, ix = g["data"][lo:hi], g["indices"][lo:hi]
            for k in r:
                s, e = ptr[k] - lo, ptr[k + 1] - lo
                D.append(d[s:e])
                I.append(ix[s:e])
                P.append(P[-1] + e - s)
        return (
            sp.csr_matrix((np.concatenate(D), np.concatenate(I), np.array(P)), shape=(len(rows), shape[1])),
            rows,
        )


def _labels(values):
    """Clone labels as str, None where missing."""
    lab = pd.Series(values).astype(str)
    return np.where(lab.isin(["", "nan", "None", "NaN"]), None, lab.to_numpy()).astype(object)


def load_larry(day):
    """LARRY counts of one day (final_data/mouse_LSK_LARRY/filtered: 33,362 cells, all 25,289 genes; gene names in
    capitals); CP10k uses total_counts."""
    s = os.path.join(FINALIZED, "LARRY_data", "filtered")
    obs = pd.read_csv(os.path.join(s, "obs_metadata.csv"), index_col=0)
    X = sio.mmread(os.path.join(s, "larry_qc_counts.mtx")).tocsr().astype(np.float32)
    g = np.array(open(os.path.join(s, "genes.txt")).read().upper().split())
    assert X.shape == (len(obs), len(g)) and np.all(X.data == np.round(X.data)), "filtered LARRY counts"
    keep = (obs["library"].str.extract(r"_d(\d+)_")[0] == str(day)).to_numpy()
    lib = obs["total_counts"].to_numpy(float)
    return X[keep], g, g, _labels(obs["larry_clone_singletcode"])[keep], lib[keep]


def load_celltag(tp):
    """CellTag cells of one time point (2 or 4 = day 2.5 or 5); the values are already log1p(CP10k)."""
    p = os.path.join(REAL, "cellTag3_data", "celltag_clones_repaired_nopad.h5ad")
    obs, var = h5_obs_var(p)
    X = h5_csr(p).astype(np.float32)
    keep = (obs["Time point"].astype(str) == str(tp)).to_numpy()
    c = obs["repaired_clone"].astype(float).to_numpy()
    lab = np.array([None if np.isnan(v) else f"c{int(v)}" for v in c], dtype=object)
    g = var.index.astype(str).to_numpy()
    return X[keep], g, g, lab[keep], None  # X = log1p(CP10k) already


def load_watermelon(stage):
    """QC-filtered Watermelon counts of one stage (the lists use naive)."""
    qc = os.path.join(FINALIZED, f"Watermelon_{stage}_data", "qc_filtered")
    obs = pd.read_csv(os.path.join(qc, "obs_metadata.csv"), index_col=0, dtype={"replicate": str})
    X = sio.mmread(os.path.join(qc, f"watermelon_{stage}_qc_counts.mtx"))
    X = (X if X.shape[0] == len(obs) else X.T).tocsr().astype(np.float32)
    g = np.array(open(os.path.join(qc, "genes.txt")).read().split())
    return X, g, g, _labels(obs["fatemap_clone_singletcode"]), np.asarray(X.sum(1)).ravel()


def load_spacebar():
    """SpaceBar raw counts of the genes measured in all five sections; clones are separate in each section."""
    d = os.path.join(REAL, "SpaceBar_data")
    panels = []
    # gene columns = between object_id and the first bc_ column
    for i in range(1, 6):
        hd = (
            open(os.path.join(d, f"Section{i}_cell_by_gene_clustered.csv")).readline().rstrip("\n").split(",")
        )
        panels.append(hd[2 : [k for k, x in enumerate(hd) if x.startswith("bc_")][0]])
    common = [x for x in panels[0] if all(x in p for p in panels)]
    mats, labs = [], []
    for i in range(1, 6):
        df = pd.read_csv(
            os.path.join(d, f"Section{i}_cell_by_gene_clustered.csv"),
            usecols=["object_id", "bc_cluster"] + common,
            index_col="object_id",
        )
        mats.append(sp.csr_matrix(df[common].to_numpy(dtype=np.float32)))
        labs += [None if np.isnan(v) else f"Section{i}:{int(v)}" for v in df["bc_cluster"].to_numpy(float)]
    g = np.array(common)
    return sp.vstack(mats).tocsr(), g, g, np.array(labs, dtype=object), None  # raw counts as is


def load_petrace(stage="E9.5"):
    """PEtracer counts of the sister pairs of one stage, three embryos pooled. The label of a pair is its
    embryo, tree and parent node."""
    Xs, labs, libs, genes = [], [], [], None
    for r in (1, 2, 3):
        p = os.path.join(REAL, "PeTrace", f"{stage}-R{r}.h5td")
        with h5py.File(p, "r") as f:
            cells = ad.io.read_elem(f["obs"]).index.astype(str)
            trees = json.loads(f["obst"][()].decode())
            var = ad.io.read_elem(f["var"])
        pos = pd.Series(np.arange(len(cells)), index=cells)
        row_lab = {}
        # sister pair = the only two children of one node, split at most 1 day before collection
        for tname, t in trees.items():
            for par, ch in t["edges"].items():
                lv = [pos[c] for c in ch if c in pos.index]
                if len(ch) == 2 and len(lv) == 2 and t["nodes"][par]["time"] >= float(stage[1:]) - 1:
                    for k in lv:
                        row_lab[k] = f"R{r}:{tname}:{par}"
        del trees
        rows = np.array(sorted(row_lab))
        X, rows = h5_csr(p, rows)
        X = X.astype(np.float32)
        assert np.all(X.data[:100000] == np.round(X.data[:100000])), "PeTrace X is not integer counts"
        Xs.append(X)
        labs.append(np.array([row_lab[k] for k in rows], dtype=object))
        libs.append(np.asarray(X.sum(1)).ravel())
        g = var.index.astype(str).to_numpy()
        assert genes is None or (genes == g).all()
        genes = g
    return sp.vstack(Xs).tocsr(), genes, genes, np.concatenate(labs), np.concatenate(libs)


def load_dtt():
    """DTT counts of the strict sister pairs, whatever their cell types."""
    d = os.path.join(FINALIZED, "DTT_mouse_data")  # sister pairs of any cell type
    z = np.load(os.path.join(d, "counts_sister_pairs_and_single_cells.npz"), allow_pickle=True)
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])).astype(np.float32)
    cells = pd.read_csv(os.path.join(d, "counts_sister_pairs_and_single_cells_cells.csv"))
    m = pd.read_csv(os.path.join(d, "matrix_column_to_ensembl.csv")).sort_values("matrix_column_0based")
    assert X.shape == (len(cells), len(m))
    pairs = pd.read_csv(os.path.join(d, "sister_pairs_strict.csv"))
    lab = pd.Series(None, index=cells.cell_id, dtype=object)
    for a, b, n in zip(pairs.cell_A, pairs.cell_B, pairs.node):
        lab[a] = f"n{n}"
        lab[b] = f"n{n}"
    assert (
        lab.notna().sum() == 2 * len(pairs) == (cells.role == "twin").sum()
    ), "sister cells != twin cells of the counts file"
    return (
        X,
        m["rowname"].astype(str).to_numpy(),
        m["gene_short_name"].astype(str).to_numpy(),
        lab.to_numpy(),
        np.asarray(X.sum(1)).ravel(),
    )


def load_fm(ds):
    """Melanoma, vemurafenib-treated (FM01) or untreated (FM06): the QC-filtered counts, every cell; library =
    all genes of the cell."""
    qc = os.path.join(FINALIZED, f"{ds}_data", "qc_filtered")
    obs = pd.read_csv(os.path.join(qc, "obs_metadata.csv"), index_col=0, dtype={"replicate": str})
    X = sio.mmread(os.path.join(qc, f"{ds.lower()}_qc_counts.mtx"))
    X = (X if X.shape[0] == len(obs) else X.T).tocsr().astype(np.float32)
    g = np.array(open(os.path.join(qc, "genes.txt")).read().split())
    return X, g, g, _labels(obs["fatemap_clone_singletcode"]), np.asarray(X.sum(1)).ravel()


def load_hesc(tp):
    """hESC endoderm (endo2), time point "T0" / "T15": the cells and clones of the final hESC analysis
    (final_figure_data/hesc_data_analysis/preprocessing: endo2 h5ad + clone_labels.csv = singletCode calls with
    min 4 UMI / dominance 50 / diff 0), every cell of the time point with a clone label; library = all genes of
    the cell (CP10k, as paper_analysis/hesc_data_analysis/analysis_code/inference/common.py)."""
    d = os.path.join(ROOT, "final_figure_data", "hesc_data_analysis", "preprocessing")
    h5 = os.path.join(d, "endo2_counts_mito20_min200genes.h5ad")
    table = pd.read_csv(os.path.join(d, "clone_labels.csv"), keep_default_na=False)
    obs, var = h5_obs_var(h5)
    assert (
        table.cell.values == obs.index.astype(str).values
    ).all(), "clone_labels.csv is not in the h5ad cell order"
    rows = np.flatnonzero((obs.timepoint.astype(str).to_numpy() == tp) & (table.clone.to_numpy() != ""))
    X, rows = h5_csr(h5, rows)
    X = X.astype(np.float32)
    g = var.index.astype(str).to_numpy()
    return X, g, g, table.clone.to_numpy()[rows].astype(object), np.asarray(X.sum(1)).ravel()


def load_michaels(sample):
    """Michaels et al. 2024 human T-cell progenitors, sample "T1" (day 5) / "T2" (day 10): the cells and clones
    of real_data_analysis_and_melanoma (QC h5ads: mito <= 20 %, >= 200 genes, integer counts; clone labels
    cell_to_clone.csv); library = all genes of the cell."""
    d = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma", "final_data")
    h5 = os.path.join(d, "t_cell_Michaels_counts", f"michaels_{sample}_qc.h5ad")
    obs, var = h5_obs_var(h5)
    c = pd.read_csv(os.path.join(d, "t_cell_Michaels", "cell_to_clone.csv"))
    c = c[c["sample"] == sample]
    cells = [f"{sample}|{b}-1" for b in c.cell_barcode]
    # labelled cells that fail the QC (T1 0, T2 13: in the raw GEO matrix, not in the QC h5ad) are
    # dropped: 1,897 / 2,208 cells kept
    dropped = len(set(cells) - set(obs.index.astype(str)))
    assert (
        c.cell_barcode.is_unique and dropped == {"T1": 0, "T2": 13}[sample]
    ), f"{dropped} labelled cells not in the QC matrix"
    clone = pd.Series(c.clone_id.to_numpy(), index=cells).reindex(obs.index.astype(str))
    rows = np.flatnonzero(clone.notna().to_numpy())
    X, rows = h5_csr(h5, rows)
    X = X.astype(np.float32)
    g = var.index.astype(str).to_numpy()
    assert len(set(g)) == len(g) and np.all(
        X.data == np.round(X.data)
    ), "Michaels genes not unique or counts not integer"
    return X, g, g, clone.to_numpy()[rows].astype(object), np.asarray(X.sum(1)).ravel()


LOADERS = {
    "melanoma_treated_FM01": lambda: load_fm("FM01"),
    "melanoma_untreated_FM06": lambda: load_fm("FM06"),
    "hESC_0h": lambda: load_hesc("T0"),
    "hESC_15h": lambda: load_hesc("T15"),
    "mouse_LSK_LARRY_d2": lambda: load_larry(2),
    "mouse_LSK_LARRY_d4": lambda: load_larry(4),
    "mouse_LSK_LARRY_d6": lambda: load_larry(6),
    "mouse_LSK_CellTag_d2": lambda: load_celltag(2),
    "mouse_LSK_CellTag_d4": lambda: load_celltag(4),
    "breast_cancer_Watermelon_naive": lambda: load_watermelon("naive"),
    "melanoma_xenograft_SpaceBar": load_spacebar,
    "mouse_embryo_PEtracer_E9.5": load_petrace,
    "mouse_embryo_DTT_E13.5": load_dtt,
}
# T-cell progenitors
LOADERS["t_cell_Michaels_T1"] = lambda: load_michaels("T1")
LOADERS["t_cell_Michaels_T2"] = lambda: load_michaels("T2")
GENOME["t_cell_Michaels_T1"] = GENOME["t_cell_Michaels_T2"] = "hg38"


# not reported as TFs in any z-score list (as the melanoma figure): a histone, also left out as target
NOT_REGULATORS = {"CENPA"}
# dataset -> labelled cells before singletons are dropped (filled by load)
LABELLED_CELLS = {}


def load(name, twin_clones_only=False):
    """Labelled cells of one dataset: (X csr float32, keys, symbols, clone str array, factor or None).

    twin_clones_only: keep only cells of clones with at least two cells. The pair lists and their scores use
    True, so that singletons count neither for the 5 % detection filter nor for the scores. The library size of a
    cell does not depend on it."""
    X, keys, symbols, lab, lib = LOADERS[name]()
    # missing labels can be None or NaN (load_dtt: pandas fills pd.Series(None, dtype=object) with NaN)
    has = pd.notna(pd.Series(lab, dtype=object)).to_numpy()
    if twin_clones_only:
        LABELLED_CELLS[name] = int(has.sum())
        size = pd.Series(lab[has].astype(str)).value_counts()
        has[has] = size.reindex(lab[has].astype(str)).to_numpy() >= 2
    X, lab = X[has].tocsr(), lab[has].astype(str)
    factor = None
    if lib is not None:
        lib = np.asarray(lib, float)[has]
        factor = (1e4 / np.where(lib > 0, lib, 1)).astype(np.float32)
    return X, np.asarray(keys), np.asarray(symbols), lab, factor
