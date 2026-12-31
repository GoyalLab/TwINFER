"""Data shared by the inference scripts of the two-time-point hESC endoderm analysis: cells, genes, expression, ChIP edges.

Cells    : cells with a clone label (preprocessing/clone_labels.csv).
Genes    : "universe" = genes detected (> 0 counts) in >= 5 % of those cells at 0 h AND at 15 h.
Values   : counts per 10,000 of the cell's total counts.
Edges    : ChIP-Atlas TF -> gene edges (preprocessing/chip_atlas_tf_gene_edges.tsv) between universe genes, TF -> non-TF, targets on exclusion list B removed."""
# %% Imports
import functools, json, os, sys
from pathlib import Path
import anndata as ad, h5py, numpy as np, pandas as pd

# %% Settings
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
sys.path.insert(0, str(HERE.parents[3] / "package"))        # REMINDER: replace with the pip-installed twinfer at release
sys.path.insert(0, str(HERE.parents[1] / "preprocessing_code"))
from twinfer.inference.coexpression_decomposition_z_scores import clone_twin_stats_matrix
import settings as pre

DATA = ROOT / "final_figure_data/hesc_data_analysis"
OUT = DATA / "analysis_data/inference"
PRE = DATA / "preprocessing"
CFG = json.loads((HERE / "settings.json").read_text())
MIN_DETECTION = CFG["min_detection"]
TWINS = functools.partial(clone_twin_stats_matrix, variance="normal_approximation", include_singletons=False)    # clones with at least two cells at the time point


# %% Functions
def tf_names():
    """Upper-case names of the TFs of the Lambert catalogue, also under the names the data uses for them (gene_names_to_match.csv)."""
    other = pd.read_csv(pre.path("gene_names_to_match"))
    return {l.strip().upper() for l in open(pre.path("tf_catalogue")) if l.strip()} | set(other.gene[other.use == "TF"])


def stage1_cutoff(folder):
    """Smallest |z_rho| at 15 h that is significant after Benjamini-Hochberg over the ChIP TF-target pairs (written by tf_pairs.py)."""
    return float(pd.read_csv(folder / "stage1_cutoff.csv").z_rho_cutoff.iloc[0])


def excluded_genes():
    """Genes on the exclusion list (union of all categories), also under the names the data uses for them (gene_names_to_match.csv)."""
    other = pd.read_csv(pre.path("gene_names_to_match"))
    return set(json.load(open(ROOT / CFG["exclusion_list"]))["_union_all"]) | set(other.gene[other.use == "excluded gene"])


class Data:
    """X[t] (cells x universe genes), clone[t], detection[t], genes (universe, sorted), column index u."""

    def __init__(self):
        """Read the clone labels and the expression matrix of the cells with a clone at 0 h (T0) and 15 h (T15): clone per cell, detection per gene, genes kept and the clones measured at both times."""
        table = pd.read_csv(PRE / "clone_labels.csv", keep_default_na=False)
        with h5py.File(pre.path("h5ad"), "r") as f:
            obs = ad.io.read_elem(f["obs"]); names = ad.io.read_elem(f["var"]).index.astype(str).to_numpy(); ptr = f["X/indptr"][:]
            assert (table.cell.values == obs.index.astype(str).values).all()
            timepoint = obs.timepoint.astype(str).to_numpy(); clone = table.clone.to_numpy()
            rows = {t: np.flatnonzero((timepoint == t) & (clone != "")) for t in ("T0", "T15")}
            detection = {}
            for t, r_ in rows.items():
                n = np.zeros(len(names))
                for r in r_: n[f["X/indices"][ptr[r]:ptr[r + 1]]] += 1
                detection[t] = pd.Series(n / len(r_), index=names)
            keep = (detection["T0"] >= MIN_DETECTION) & (detection["T15"] >= MIN_DETECTION)
            self.genes = np.array(sorted(set(names[keep.values])))
            position = pd.Series(np.arange(len(names)), index=names)
            column = -np.ones(len(names), int); column[position[self.genes].values] = np.arange(len(self.genes))
            self.X = {}
            for t, r_ in rows.items():
                X = np.zeros((len(r_), len(self.genes)), np.float32)
                for k, r in enumerate(r_):
                    a, b = ptr[r], ptr[r + 1]; j = f["X/indices"][a:b]; v = f["X/data"][a:b].astype(float); m = column[j] >= 0
                    X[k, column[j[m]]] = v[m] / v.sum() * 1e4
                self.X[t] = X
        self.clone = {t: clone[rows[t]] for t in rows}
        self.detection = {t: detection[t][self.genes] for t in rows}
        self.u = pd.Series(np.arange(len(self.genes)), index=self.genes)
        self.cross = np.intersect1d(self.clone["T0"], self.clone["T15"])

    def heritability(self, t):
        """Heritability h of every gene at time ``t``, computed in blocks of 1,000 genes from the twin statistics."""
        h = np.zeros(len(self.genes))
        for a in range(0, len(self.genes), 1000):
            h[a:a + 1000] = TWINS(self.X[t][:, a:a + 1000].astype(float), self.X[t][:, :1].astype(float), self.clone[t], keys=["h_x"])["h_x"].ravel()
        return pd.Series(h, index=self.genes)

    def edges(self, path):
        """ChIP edges TF -> non-TF between universe genes; targets on exclusion list B are removed (the list is not applied to TFs)."""
        tfs, genes = tf_names(), set(self.genes)
        targets = genes - excluded_genes()
        e = pd.read_csv(path, sep="\t", header=None, names=["x", "y"])
        return e[e.x.isin(genes) & e.y.isin(targets) & (e.x != e.y) & ~e.y.str.upper().isin(tfs)].drop_duplicates().reset_index(drop=True)
