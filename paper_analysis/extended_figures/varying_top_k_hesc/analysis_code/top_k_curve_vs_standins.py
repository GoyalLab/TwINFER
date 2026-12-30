#!/usr/bin/env python3
"""Top-K curves, K = 1 ... 1000: share of calls TF -> target among the K highest-scoring edges of GRNBoost2, GENIE3 and SCODE, in the data and in the stand-in genes.

Figure  : extended_figures / varying_top_k_hesc (plotted by plot_code/plot_top_k_curve.py).
Design  : the same edges, scores, direction vote and tie rule as top_k_vs_standins.py (all-gene fits, TF -> non-TF ChIP-Atlas edges with both heritabilities > 0, ranked
          by the larger of the two directions; ties at the K-th score share the remaining slots), evaluated at every K from 1 to 1000 at once:
          data        TF edges sorted by score, forward calls among the top K for every K.
          stand-ins   the same 1,000 draws; in every draw the pooled stand-in edges (top 1000 per stand-in gene are enough for K <= 1000) are sorted and the forward
                      calls among the top K are counted for every K. Curve = forward calls summed over draws / (K x draws), the pooled stand-in share of top_k_vs_standins.py.
          "all"       read from top_k_vs_standins_plot_data.csv (K = all edges of the list), written by top_k_vs_standins.py.
Inputs  : final_figure_data/hesc_data_analysis/input_folder (hesc_data_analysis/analysis_code/link_inputs.py); top_k_vs_standins_plot_data.csv (for "all").
Output  : final_figure_data/extended_figures/varying_top_k_hesc/plot_data/top_k_curve_vs_standins_plot_data.csv (method, kind, K, tf_first_fraction)
Usage   : python3 top_k_curve_vs_standins.py      Root = env TWINFER_PROJECT_ROOT, else six levels above the code folder.
Requires: numpy, pandas.      Runtime: a few minutes, about 2 GB."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve()
ROOT = Path(os.environ.setdefault("TWINFER_PROJECT_ROOT", str(HERE.parents[6])))
sys.path.insert(0, str(HERE.parents[3] / "hesc_data_analysis/analysis_code"))
from direction_vs_standins import OtherMethods, scores, METHODS

OUT = ROOT / "final_figure_data/extended_figures/varying_top_k_hesc/plot_data"
IN = ROOT / "final_figure_data/hesc_data_analysis/input_folder"
K_MAX = 1000


def forward_curve(s, f, k_max=K_MAX):
    """Forward calls among the top k for k = 1 ... k_max (ties at the k-th score share the remaining slots); needs len(s) >= k_max."""
    o = np.argsort(-s, kind="stable"); s, f = s[o][:], f[o]
    new = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(new) - 1
    start = np.flatnonzero(new); size = np.diff(np.r_[start, len(s)])
    fsum = np.add.reduceat(f.astype(float), start)
    before = np.r_[0.0, np.cumsum(fsum)][:-1]                  # forward calls of the groups above each group
    k = np.arange(1, k_max + 1); g = gid[k - 1]
    return before[g] + (k - start[g]) / size[g] * fsum[g]


if __name__ == "__main__":
    draws = pd.read_csv(IN / "standin_draws.csv.gz")
    draw_keys = [(d, list(zip(g.TF, g.cand))) for d, g in draws.groupby("draw")]
    om = OtherMethods()
    i, j = om.index[om.edges.x].values, om.index[om.edges.y].values
    targets = om.edges.groupby("x").y.apply(lambda s: om.index[s].values).to_dict()
    K = np.arange(1, K_MAX + 1); rows = []
    for method in METHODS:
        m = om.load(method)
        rows.append(pd.DataFrame(dict(method=method, kind="TF pairs", K=K, tf_first_fraction=forward_curve(*scores(m, i, j)) / K)))
        store = {}
        for t, cand in draws[["TF", "cand"]].drop_duplicates().itertuples(index=False):
            y, c = targets[t], om.index[cand]
            y = y[y != c]
            s, f = scores(m, c, y)
            if len(s) > K_MAX:
                keep = s >= np.partition(s, -K_MAX)[-K_MAX]
                s, f = s[keep], f[keep]
            store[(t, cand)] = (s.astype(np.float32), f.astype(np.float32))
        del m
        total = np.zeros(K_MAX)
        for d, keys in draw_keys:
            s = np.concatenate([store[x][0] for x in keys]); f = np.concatenate([store[x][1] for x in keys])
            assert len(s) >= K_MAX, f"draw {d} has fewer than {K_MAX} edges"
            total += forward_curve(s, f)
        rows.append(pd.DataFrame(dict(method=method, kind="stand-ins", K=K, tf_first_fraction=total / (K * len(draw_keys)))))
        print(method, "done", flush=True)
    allk = pd.read_csv(OUT / "top_k_vs_standins_plot_data.csv", dtype={"K": str}); allk = allk[allk.K == "all"]
    for kind, col in (("TF pairs", "TF_share"), ("stand-ins", "standin_share_pooled")):
        rows.append(pd.DataFrame(dict(method=allk.method, kind=kind + " (all edges)", K=-1, tf_first_fraction=allk[col].values)))
    out = pd.concat(rows); out.to_csv(OUT / "top_k_curve_vs_standins_plot_data.csv", index=False)
    chk = pd.read_csv(OUT / "top_k_vs_standins_plot_data.csv", dtype={"K": str})                  # the six-K table must be reproduced exactly
    for method in METHODS:
        for k in (10, 20, 50, 100, 1000):
            r = chk[(chk.method == method) & (chk.K == str(k))].iloc[0]
            a = out[(out.method == method) & (out.kind == "TF pairs") & (out.K == k)].tf_first_fraction.iloc[0]
            b = out[(out.method == method) & (out.kind == "stand-ins") & (out.K == k)].tf_first_fraction.iloc[0]
            assert abs(a - r.TF_share) < 1e-9 and abs(b - r.standin_share_pooled) < 1e-6, (method, k, a, r.TF_share, b, r.standin_share_pooled)
    print("curve values equal the six-K table at K = 10, 20, 50, 100, 1000 (max tolerance 1e-6)")
