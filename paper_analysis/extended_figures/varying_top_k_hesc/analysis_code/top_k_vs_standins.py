#!/usr/bin/env python3
"""Direction of the top-K calls of GRNBoost2, GENIE3 and SCODE (TF -> target vs target -> TF) against stand-in genes, for K = 10 ... all (hESC endoderm, 15 h).

Figure  : extended_figures / varying_top_k_hesc (its "all" values are read by top_k_curve_vs_standins.py, whose table plot_code/plot_top_k_curve.py plots).
Design  : the analysis of hesc_data_analysis/analysis_code/direction_vs_standins.py with the number of calls K set by hand instead of by TwINFER's Benjamini-Hochberg count:
          real data   the top K TF -> non-TF ChIP-Atlas edges (both heritabilities > 0), ranked by the larger of the two directions (importance / target column sum for
                      GRNBoost2 and GENIE3, |A| for SCODE); the direction is the larger side; ties at the K-th score share the remaining slots.
          stand-ins   the same 1,000 draws (one matched non-TF gene per TF); in every draw the top K edges of that draw's list. Statistic: share of calls TF -> target;
                      p = (1 + draws with share >= TF share) / (1 + draws used). K = "all": every edge of the list (no ranking), in the data and in every draw.
          K larger than a list: the whole list. The functions and inputs are those of direction_vs_standins.py (imported, not copied).
Inputs  : final_figure_data/hesc_data_analysis/input_folder (made by hesc_data_analysis/analysis_code/link_inputs.py).
Outputs : final_figure_data/extended_figures/varying_top_k_hesc/plot_data/top_k_vs_standins_plot_data.csv
          final_figure_data/extended_figures/varying_top_k_hesc/analysis_data/top_k_vs_standins_per_draw.csv
Usage   : python3 top_k_vs_standins.py      Root = env TWINFER_PROJECT_ROOT, else six levels above the code folder.
Requires: numpy, pandas.      Runtime: a few minutes, about 3 GB (only the top 1000 edges per stand-in gene are kept, plus totals for "all")."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve()
ROOT = Path(os.environ.setdefault("TWINFER_PROJECT_ROOT", str(HERE.parents[6])))
sys.path.insert(0, str(HERE.parents[3] / "hesc_data_analysis/analysis_code"))
from direction_vs_standins import OtherMethods, scores, forward_of_top, METHODS      # same loaders / scores / tie rule as the butterfly figure

OUT = ROOT / "final_figure_data/extended_figures/varying_top_k_hesc"
IN = ROOT / "final_figure_data/hesc_data_analysis/input_folder"
KS = [10, 20, 50, 100, 1000, "all"]
K_MAX = 1000                                          # numeric K up to here are exact from the per-gene top-K_MAX lists


def top_share(s, f, k):
    """Forward calls and number of calls among the top k of (scores s, forward votes f); k = 'all' uses every edge."""
    if k == "all": return float(f.sum()), len(f)
    k = min(k, len(s))
    return float(forward_of_top(s, f, k)), k


if __name__ == "__main__":
    draws = pd.read_csv(IN / "standin_draws.csv.gz")
    draw_keys = [(d, list(zip(g.TF, g.cand))) for d, g in draws.groupby("draw")]
    om = OtherMethods()
    i, j = om.index[om.edges.x].values, om.index[om.edges.y].values
    targets = om.edges.groupby("x").y.apply(lambda s: om.index[s].values).to_dict()
    rows, per_draw = [], []
    for method in METHODS:
        m = om.load(method)
        s_all, f_all = scores(m, i, j)
        real = {k: top_share(s_all, f_all, k) for k in KS}
        store, total = {}, {}
        for t, cand in draws[["TF", "cand"]].drop_duplicates().itertuples(index=False):
            y, c = targets[t], om.index[cand]
            y = y[y != c]
            s, f = scores(m, c, y)
            total[(t, cand)] = (float(f.sum()), len(f))
            if len(s) > K_MAX:
                keep = s >= np.partition(s, -K_MAX)[-K_MAX]
                s, f = s[keep], f[keep]
            store[(t, cand)] = (s.astype(np.float32), f.astype(np.float32))
        del m
        sd = {k: [] for k in KS}
        for d, keys in draw_keys:
            s = np.concatenate([store[k][0] for k in keys]); f = np.concatenate([store[k][1] for k in keys])
            for k in KS:
                if k == "all": fw, n = sum(total[x][0] for x in keys), sum(total[x][1] for x in keys)
                else: fw, n = top_share(s, f, k)
                if n > 0: sd[k].append((d, fw, n))
        for k in KS:
            o = pd.DataFrame(sd[k], columns=["draw", "forward", "calls"])
            per_draw.append(o.assign(method=method, K=str(k)))
            fw, n = real[k]; share = fw / n
            ge = int(((o.forward / o.calls) >= share - 1e-12).sum())
            rows.append(dict(method=method, K=str(k), calls=n, TF_forward=fw, TF_reverse=n - fw, TF_share=share, standin_share_pooled=o.forward.sum() / o.calls.sum(),
                             draws=len(o), draws_ge=ge, p=(1 + ge) / (len(o) + 1)))
        print(method, "done", flush=True)
    out = pd.DataFrame(rows)
    for k in ("plot_data", "analysis_data"): (OUT / k).mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "plot_data/top_k_vs_standins_plot_data.csv", index=False)
    pd.concat(per_draw).to_csv(OUT / "analysis_data/top_k_vs_standins_per_draw.csv", index=False)
    print(out.to_string(index=False))
