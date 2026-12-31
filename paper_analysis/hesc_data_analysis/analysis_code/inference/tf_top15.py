#!/usr/bin/env python3
"""The 15 most co-expressed TFs and the statistics and direction test of all their pairs.

Selection : all pairs of universe TFs (Lambert catalogue; ChIP is not used), ranked by |Spearman rho| at 15 h, twin cells only;
            the first 15 distinct TFs down the ranking.
Pairs     : the 105 pairs (x before y alphabetically): rho, z_rho, rho_s, z_rho_s, rho_Delta, z_rho_Delta (twin cells, package defaults),
            h at 0 h, and the direction test of direction_test.py (a direction x -> y is untestable, NaN, if h(y) <= 0).
Inputs    : h5ad, preprocessing/, stage1_cutoff.csv of tf_pairs.py.
Outputs   : analysis_data/inference/top15/{tf_list.csv, pairs_statistics.csv.gz, pairs_direction.csv.gz}
Usage     : python3 tf_top15.py      Runtime: a few minutes, < 4 GB."""
# %% Imports
import numpy as np, pandas as pd
from common import OUT, TWINS, Data, clone_twin_stats_matrix, stage1_cutoff, tf_names
from direction_test import direction_test

# %% Settings
N_TFS = 15

# %% Main
if __name__ == "__main__":
    d = Data(); out = OUT / "top15"; out.mkdir(parents=True, exist_ok=True)
    tfs = np.array([g for g in d.genes if g.upper() in tf_names()])
    X = d.X["T15"][:, d.u[tfs].values].astype(float)
    s = TWINS(X, X, d.clone["T15"], keys=["rho", "z_rho"])
    i, j = np.triu_indices(len(tfs), 1)
    ranking = pd.DataFrame({"x": tfs[i], "y": tfs[j], "s15_rho": s["rho"][i, j], "s15_z_rho": s["z_rho"][i, j]})
    ranking = ranking.assign(a=ranking.s15_rho.abs()).sort_values("a", ascending=False, kind="stable")
    chosen = []
    for x, y in zip(ranking.x, ranking.y):
        for g in (x, y):
            if g not in chosen and len(chosen) < N_TFS: chosen.append(g)
        if len(chosen) == N_TFS: break
    pd.DataFrame({"rank": np.arange(1, N_TFS + 1), "tf": chosen}).to_csv(out / "tf_list.csv", index=False)
    p = ranking[ranking.x.isin(chosen) & ranking.y.isin(chosen)].drop(columns="a").sort_values(["x", "y"]).reset_index(drop=True)
    p["pass_stage1_15h"] = p.s15_z_rho.abs() >= stage1_cutoff(OUT) - 1e-9
    keys = ["rho_s", "z_rho_s", "rho_Delta", "z_rho_Delta"]
    for x, ix in p.groupby("x").indices.items():
        t = clone_twin_stats_matrix(d.X["T15"][:, [d.u[x]]].astype(float), d.X["T15"][:, d.u[p.y.values[ix]].values].astype(float), d.clone["T15"], keys=keys)
        for k in keys: p.loc[ix, f"tw15_{k}"] = t[k].ravel()
    h0 = d.heritability("T0"); p["h0_x"], p["h0_y"] = h0.reindex(p.x).values, h0.reindex(p.y).values
    p.to_csv(out / "pairs_statistics.csv.gz", index=False)
    r = direction_test(d, p[["x", "y"]])
    r.loc[r.h0_y <= 0, "p_dir_fw"] = np.nan; r.loc[r.h0_x <= 0, "p_dir_rv"] = np.nan
    r.to_csv(out / "pairs_direction.csv.gz", index=False)
    print("TFs:", chosen, "| pairs", len(p), "| Stage I", int(p.pass_stage1_15h.sum()))
