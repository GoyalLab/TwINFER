#!/usr/bin/env python3
"""Pair table of the GRNBoost2 and GENIE3 networks of the 15 most co-expressed TFs (hPSC endoderm), companion of tf_network_top15.

Figure   : tf_network_top15_grnboost2_genie3 (plotted by plot_code/plot_tf_network_top15_methods.py).
TFs      : the 15 TFs of tf_network_top15.py; all 105 pairs.
Scores   : all-gene fits (pooled 0 h + 15 h cells); share(x -> y) = importance(x -> y) / sum of the importances into y; a pair's score is the larger of its two
           directions and its direction is the larger side.
Edges    : each method gets as many edges as the TwINFER panel of tf_network_top15 has (N pairs): its N highest-scoring pairs of the 105.
Weight   : the pair's score; the plot colours each edge by it. GRNBoost2 and GENIE3 give no sign of regulation (rho at 15 h is kept in the table).
Inputs   : plot_data/tf_network_top15_plot_data.csv (tf_network_top15.py), input_folder/{grnboost2,genie3}_all_genes_importance.npz.
Output   : plot_data/tf_network_top15_methods_plot_data.csv
Usage    : python tf_network_top15_methods.py      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas.      Runtime: under a minute, about 1 GB."""
# %% Imports
import os
from pathlib import Path
import numpy as np, pandas as pd

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
DATA = ROOT / "final_figure_data/hpsc_data_analysis"
IN = DATA / "input_folder"

# %% Main
if __name__ == "__main__":
    t = pd.read_csv(DATA / "plot_data/tf_network_top15_plot_data.csv")
    n_edges = int(t.twinfer_edge.sum())
    out = []
    for method in ("GRNBoost2", "GENIE3"):
        z = np.load(IN / f"{method.lower()}_all_genes_importance.npz", allow_pickle=True)
        g = pd.Series(np.arange(len(z["genes"])), index=list(z["genes"]))
        m = z["importance"].astype(float)
        total = m.sum(0); total[total == 0] = 1
        i, j = g[t.x].values, g[t.y].values
        p = t[["x", "y", "s15_rho", "twinfer_edge", "call_fw", "call_rv"]].copy()
        p["method"] = method
        p["share_fw"], p["share_rv"] = m[i, j] / total[j], m[j, i] / total[i]
        p["score"] = np.maximum(p.share_fw, p.share_rv)
        p["rank"] = p.score.rank(ascending=False, method="first").astype(int)
        p["edge"] = p["rank"] <= n_edges
        assert (p.share_fw[p.edge] != p.share_rv[p.edge]).all()
        p["regulator"] = np.where(p.share_fw > p.share_rv, p.x, p.y)
        p["target"] = np.where(p.share_fw > p.share_rv, p.y, p.x)
        out.append(p)
        e = p[p.edge]
        both = e[e.twinfer_edge]
        head = both[both.call_fw ^ both.call_rv]
        agree = int(((head.regulator == head.x) == head.call_fw).sum())
        print(f"{method}: {len(e)} edges | also TwINFER edges {len(both)} | rho > 0: {int((e.s15_rho > 0).sum())}, < 0: {int((e.s15_rho < 0).sum())} "
              f"| shared edges with one TwINFER head: {len(head)}, same direction {agree}")
    a = pd.concat(out)
    k = [set(zip(p.x[p.edge], p.y[p.edge])) for p in out]
    print("pairs in both method networks:", len(k[0] & k[1]))
    a[["method", "x", "y", "regulator", "target", "share_fw", "share_rv", "score", "rank", "edge", "s15_rho", "twinfer_edge"]].to_csv(
        DATA / "plot_data/tf_network_top15_methods_plot_data.csv", index=False)
