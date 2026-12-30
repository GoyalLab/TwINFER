#!/usr/bin/env python3
"""Direction of the calls of TwINFER, GRNBoost2, GENIE3 and SCODE (TF -> target vs target -> TF), compared with stand-in genes (hESC endoderm, 15 h).

Figure  : direction_vs_standins (plotted by plot_code/plot_direction_vs_standins.py).
Calls   : TF side. TwINFER: the TF-target pairs that pass Stage I with heritability > 0 at 0 h in both genes; each direction of each pair is one test
          (p_dir), Benjamini-Hochberg at FDR 0.1 over both directions of all pairs. GRNBoost2 / GENIE3 / SCODE: as many calls as TwINFER (N), the top N
          TF -> non-TF ChIP-Atlas edges with both heritabilities > 0, ranked by the larger of the two directions (importance / target column sum for
          GRNBoost2 and GENIE3, |A| for SCODE); the direction is the larger side.
Stand-ins: 1,000 draws (one matched non-TF gene per TF, the same draws for every method). In every draw TwINFER gets its own Benjamini-Hochberg (FDR 0.1)
          on that draw's pairs, and the other methods take the same number of top edges of that draw's list (ties at the last score share the remaining
          slots). Statistic: share of calls TF -> target; draws without calls are dropped. p = (1 + draws with share >= TF share) / (1 + draws used).
Inputs  : final_figure_data/hesc_data_analysis/input_folder (made by link_inputs.py).
          The draws, stand-ins and direction tests come from inference/.
Outputs : plot_data/direction_vs_standins_plot_data.csv, analysis_data/direction_vs_standins_per_draw.csv
Usage   : python3 direction_vs_standins.py      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires: numpy, pandas.      Runtime: a few minutes, about 4 GB."""
# %% Imports
import os
from pathlib import Path
import numpy as np, pandas as pd

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
DATA = ROOT / "final_figure_data/hesc_data_analysis"
IN = DATA / "input_folder"
FDR = 0.1
METHODS = ("GRNBoost2", "GENIE3", "SCODE")


# %% Functions
def bh_counts(p_forward, p_reverse, fdr):
    """Number of forward and reverse calls under one Benjamini-Hochberg over both directions."""
    p = np.sort(np.r_[p_forward, p_reverse])
    ok = np.nonzero(p <= fdr * np.arange(1, len(p) + 1) / len(p))[0]
    if not len(ok): return 0, 0
    return int((p_forward <= p[ok[-1]]).sum()), int((p_reverse <= p[ok[-1]]).sum())


def twinfer_pairs():
    """TF pairs and stand-in pairs (replaces_TF, x, y, p_dir_fw, p_dir_rv), Stage I with h > 0 in both genes."""
    tf = pd.read_csv(IN / "tf_pairs.csv.gz", usecols=["x", "y", "p_dir_fw", "p_dir_rv"])
    s = pd.read_csv(IN / "standin_pairs.csv.gz", usecols=["TF", "x", "y", "h0_x", "h0_y"])
    s = s[(s.h0_x > 0) & (s.h0_y > 0)].rename(columns={"TF": "replaces_TF"})[["replaces_TF", "x", "y"]]
    p = pd.read_csv(IN / "direction_all_pairs.csv.gz", usecols=["x", "y", "p_dir_fw", "p_dir_rv"])       # p_dir depends only on (x, y)
    s = s.merge(p, on=["x", "y"], how="left", validate="m:1", indicator="found")
    assert (s.found == "both").all(), "stand-in pairs without a direction test"
    return tf, s.drop(columns="found").reset_index(drop=True)


class OtherMethods:
    """All-gene fits of the other methods as matrices score[regulator, target], and the ChIP-Atlas TF -> non-TF edges with heritability > 0."""

    def __init__(self):
        """Load the gene list of the GRNBoost2 file, the ChIP-Atlas TF-gene edges (non-TF targets with h > 0 in both genes) and the heritability."""
        self.genes = list(np.load(IN / "grnboost2_all_genes_importance.npz", allow_pickle=True)["genes"])
        self.index = pd.Series(np.arange(len(self.genes)), index=self.genes)
        lambert = {l.strip().upper() for l in open(IN / "Lambert2018_TF_names.txt") if l.strip()}
        e = pd.read_csv(IN / "chip_atlas_tf_gene_edges.tsv", sep="\t", header=None, names=["x", "y"])
        e = e[e.x.isin(self.genes) & e.y.isin(self.genes) & (e.x != e.y) & ~e.y.str.upper().isin(lambert)].drop_duplicates().reset_index(drop=True)
        h = pd.read_csv(IN / "gene_heritability.csv", index_col="gene").h0
        self.edges = e[(h.reindex(e.x).values > 0) & (h.reindex(e.y).values > 0)].reset_index(drop=True)

    def load(self, method):
        """Importance matrix (regulator x target, each column divided by its total) of a method: GRNBoost2 or GENIE3 from their npz files, otherwise SCODE from its stored mean A matrix."""
        if method in ("GRNBoost2", "GENIE3"):
            z = np.load(IN / f"{method.lower()}_all_genes_importance.npz", allow_pickle=True)
            assert list(z["genes"]) == self.genes
            m = z["importance"].astype(np.float32)
            total = m.sum(0); total[total == 0] = 1
            m /= total[None, :]
            return m
        names = (IN / "scode_all_genes_names.txt").read_text().split()
        a = np.load(IN / "scode_all_genes_meanA.npy", mmap_mode="r")
        o = pd.Series(np.arange(len(names)), index=names)[self.genes].values
        return np.abs(np.asarray(a)[np.ix_(o, o)]).T.copy()          # A[target, regulator] -> score[regulator, target]


def scores(m, i, j):
    """Score (larger of the two directions) and forward vote (1, 0, or 0.5 for a tie) of the edges i -> j."""
    fw, rv = m[i, j].astype(float), m[j, i].astype(float)
    return np.maximum(fw, rv), np.where(fw > rv, 1.0, np.where(rv > fw, 0.0, 0.5))


def forward_of_top(s, f, n):
    """Number of forward calls among the top n scores; ties at the n-th score share the remaining slots."""
    cut = np.partition(s, -n)[-n]
    above, tied = s > cut, s == cut
    return f[above].sum() + (n - above.sum()) / tied.sum() * f[tied].sum()


# %% Main
if __name__ == "__main__":
    tf, standin = twinfer_pairs()
    draws = pd.read_csv(IN / "standin_draws.csv.gz")
    draw_keys = [(d, list(zip(g.TF, g.cand))) for d, g in draws.groupby("draw")]
    # ---- TwINFER ----
    n_fw, n_rv = bh_counts(tf.p_dir_fw.fillna(1).values, tf.p_dir_rv.fillna(1).values, FDR)
    N = n_fw + n_rv
    print(f"TwINFER: {len(tf)} TF pairs, {n_fw} TF -> target / {n_rv} target -> TF calls", flush=True)
    by_key = {k: (g.p_dir_fw.fillna(1).values, g.p_dir_rv.fillna(1).values) for k, g in standin.groupby(["replaces_TF", "x"])}
    tw = []
    for d, keys in draw_keys:
        v = [by_key[k] for k in keys if k in by_key]
        f, r = bh_counts(np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]), FDR)
        tw.append((d, f, f + r))
    tw = pd.DataFrame(tw, columns=["draw", "forward", "calls"])
    results, per_draw = {"TwINFER": (n_fw, N, tw[tw.calls > 0])}, [tw.assign(method="TwINFER")]
    # ---- GRNBoost2, GENIE3, SCODE ----
    om = OtherMethods()
    i, j = om.index[om.edges.x].values, om.index[om.edges.y].values
    targets = om.edges.groupby("x").y.apply(lambda s: om.index[s].values).to_dict()
    n_max = int(tw.calls.max())
    for method in METHODS:
        m = om.load(method)
        tf_forward = forward_of_top(*scores(m, i, j), N)
        store = {}
        for t, cand in draws[["TF", "cand"]].drop_duplicates().itertuples(index=False):
            y, c = targets[t], om.index[cand]
            y = y[y != c]
            s, f = scores(m, c, y)
            if len(s) > n_max:
                keep = s >= np.partition(s, -n_max)[-n_max]
                s, f = s[keep], f[keep]
            store[(t, cand)] = (s, f)
        del m
        rows = []
        for (d, keys), n in zip(draw_keys, tw.calls):
            if n == 0: continue
            s = np.concatenate([store[k][0] for k in keys]); f = np.concatenate([store[k][1] for k in keys])
            rows.append((d, forward_of_top(s, f, n), n))
        o = pd.DataFrame(rows, columns=["draw", "forward", "calls"])
        results[method] = (tf_forward, N, o)
        per_draw.append(o.assign(method=method))
        print(method, "TF forward", tf_forward, "of", N, flush=True)
    out = []
    for method, (f, n, o) in results.items():
        share, ref = f / n, o.forward / o.calls
        ge = int((ref >= share - 1e-12).sum())
        out.append(dict(method=method, TF_forward=int(f) if float(f).is_integer() else f, TF_reverse=int(n - f) if float(f).is_integer() else n - f, TF_share=share,
                        standin_share_pooled=o.forward.sum() / o.calls.sum(), draws=len(o), draws_ge=ge, p=(1 + ge) / (len(o) + 1)))
    out = pd.DataFrame(out)
    for k in ("plot_data", "analysis_data"): (DATA / k).mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA / "plot_data/direction_vs_standins_plot_data.csv", index=False)
    pd.concat(per_draw).to_csv(DATA / "analysis_data/direction_vs_standins_per_draw.csv", index=False)
    print(out.to_string(index=False))
