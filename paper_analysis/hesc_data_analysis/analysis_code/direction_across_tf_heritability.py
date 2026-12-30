#!/usr/bin/env python3
"""Fraction of direction calls TF -> target across TF heritability, for each method's top 1 % of pairs and for TwINFER's calls (hESC endoderm, 15 h).

Figure  : direction_across_tf_heritability (plotted by plot_code/plot_direction_across_tf_heritability.py).
Pairs   : TF-target pairs that pass Stage I in which both genes have a heritability at 0 h of at least the median gene (16,058 pairs).
Groups  : four groups of pairs by the TF's heritability (quartiles of the genes in that upper half).
Calls   : per group the top 1 % of the pairs of every method, direction = the better side. TwINFER ranks by the smaller p_dir (ties: smaller p_L);
          GRNBoost2 and GENIE3 by importance / target column sum, SCODE by |A|. All three are fitted on the 2,173 genes of these pairs only.
          "TwINFER calls": the calls of direction_vs_standins.py and twinfer_calls_network.py: one Benjamini-Hochberg (FDR 0.1) over both directions
          of all Stage I pairs with heritability > 0 in both genes, then split by the TF's heritability (the target may be below the median gene).
Baseline: fraction of all pairs of the group in which the TF is the more heritable gene.
Inputs  : final_figure_data/hesc_data_analysis/input_folder (made by link_inputs.py).
Output  : plot_data/direction_across_tf_heritability_plot_data.csv
Usage   : python3 direction_across_tf_heritability.py      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires: numpy, pandas.      Runtime: about 2 minutes, about 4 GB."""
# %% Imports
import os
from pathlib import Path
import numpy as np, pandas as pd

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
DATA = ROOT / "final_figure_data/hesc_data_analysis"
IN = DATA / "input_folder"
# TOP, FDR = 0.01, 0.05
TOP, FDR = 0.01, 0.1


# %% Functions
def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values) of ``p``."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(r, 1)
    return q


def pairs():
    """The 16,058 pairs with their heritability group (1-4) and the group edges."""
    cols = ["x", "y", "h0_x", "h0_y", "p_dir_fw", "p_dir_rv", "p_L_normal_fw", "p_L_normal_rv"]
    a = pd.read_csv(IN / "tf_pairs.csv.gz", usecols=cols)
    h = pd.concat([a[["x", "h0_x"]].set_axis(["g", "h"], axis=1), a[["y", "h0_y"]].set_axis(["g", "h"], axis=1)]).drop_duplicates("g").set_index("g").h
    median = h.median()
    t = a[(a.h0_x >= median) & (a.h0_y >= median)].reset_index(drop=True)
    edges = np.quantile(h[h >= median], np.linspace(0, 1, 5))
    cut = edges.copy(); cut[-1] += 1
    t["group"] = np.digitize(t.h0_x, cut)
    return t, edges


def fit_scores(t, fn):
    """Importance of x -> y and of y -> x for every pair of table ``t`` (columns x, y) from an importance file: each entry is divided by the total importance received by its target."""
    z = np.load(fn, allow_pickle=True)
    g = pd.Series(np.arange(len(z["genes"])), index=list(z["genes"]))
    m = z["importance"].astype(float)
    total = m.sum(0); total[total == 0] = 1
    i, j = g[t.x].values, g[t.y].values
    return m[i, j] / total[j], m[j, i] / total[i]


# %% Main
if __name__ == "__main__":
    t, edges = pairs()
    key, forward = {}, {}                                              # rank position (smaller = better) and called direction per method
    o = np.lexsort((np.minimum(t.p_L_normal_fw, t.p_L_normal_rv).values, np.minimum(t.p_dir_fw, t.p_dir_rv).values))
    key["TwINFER"] = np.argsort(o); forward["TwINFER"] = t.p_dir_fw.values < t.p_dir_rv.values
    names = (IN / "scode_top_half_heritable_names.txt").read_text().split()
    pos = pd.Series(np.arange(len(names)), index=names)
    a = np.loadtxt(IN / "scode_top_half_heritable_meanA.txt")
    assert a.shape == (len(names), len(names)) and set(names) == set(t.x) | set(t.y)
    i, j = pos[t.x].values, pos[t.y].values
    other = {"GRNBoost2": fit_scores(t, IN / "grnboost2_top_half_heritable_importance.npz"),
             "GENIE3": fit_scores(t, IN / "genie3_top_half_heritable_importance.npz"),
             "SCODE": (np.abs(a[j, i]).astype(float), np.abs(a[i, j]).astype(float))}
    for m, (fw, rv) in other.items():
        o = np.argsort(-np.maximum(fw, rv), kind="stable")
        key[m] = np.argsort(o); forward[m] = fw > rv
    # q = bh(np.r_[t.p_dir_fw.fillna(1).values, t.p_dir_rv.fillna(1).values])
    # call_fw, call_rv = q[:len(t)] <= FDR, q[len(t):] <= FDR
    s = pd.read_csv(IN / "tf_pairs.csv.gz", usecols=["h0_x", "h0_y", "p_dir_fw", "p_dir_rv"])      # all Stage I pairs, h > 0 in both genes
    assert ((s.h0_x > 0) & (s.h0_y > 0)).all()
    q = bh(np.r_[s.p_dir_fw.fillna(1).values, s.p_dir_rv.fillna(1).values])
    call_fw, call_rv = q[:len(s)] <= FDR, q[len(s):] <= FDR
    cut = edges.copy(); cut[-1] += 1
    call_group = np.digitize(s.h0_x, cut)                              # 0 = TF below the median gene (not in the figure)
    assert not (call_fw | call_rv)[call_group == 0].any(), "calls outside the four groups"
    rows = []
    for b in range(1, 5):
        idx = t.index[t.group == b].values
        base = float((t.h0_x.values[idx] > t.h0_y.values[idx]).mean())
        common = dict(TF_h_group=b, h_low=edges[b - 1], h_high=edges[b], pairs=len(idx), baseline_TF_more_h=base)
        n = max(1, int(round(TOP * len(idx))))
        for m in key:
            top = idx[np.argsort(key[m][idx], kind="stable")][:n]
            rows.append(dict(method=m, n_calls=n, frac_TF_to_target=forward[m][top].mean(), **common))
        # f, r = int(call_fw[idx].sum()), int(call_rv[idx].sum())
        f, r = int(call_fw[call_group == b].sum()), int(call_rv[call_group == b].sum())
        rows.append(dict(method="TwINFER calls", n_calls=f + r, frac_TF_to_target=f / (f + r) if f + r else np.nan, **common))
    out = pd.DataFrame(rows).sort_values(["method", "TF_h_group"])
    (DATA / "plot_data").mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA / "plot_data/direction_across_tf_heritability_plot_data.csv", index=False)
    print(len(t), "pairs\n", out.to_string(index=False))
