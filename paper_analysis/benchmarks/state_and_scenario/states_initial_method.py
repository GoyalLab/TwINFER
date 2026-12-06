"""Initial version of the state check (code/network_analysis/plot_real_network_final_clusters.py, 3 Sept 2026) applied to the rule-model simulations (old and new promoter).

Cells are clustered on ALL genes jointly, not gene by gene:
  features   per-cell mean of every gene's mRNA over the last 5% of the burn-in time steps (before_division file), log1p, z-score per gene
  model      GaussianMixture(full covariance, reg_covar 1e-4, n_init 5, random_state 0), k = 1 ... 6
  k*         the k >= 2 with the best silhouette (4,000 random cells), accepted only if that silhouette >= 0.15 and BIC(k*) < BIC(k = 1); otherwise k* = 1 (a single state). A silhouette < 0.25 is flagged "weak".
Same constants as the original (WINDOW_FRAC, K_MAX, SIL_MIN, SIL_WEAK, N_INIT).

Inputs  : simulation_data/<folder>/<network>/<network>_rep<k>_before_division.csv and _metadata.json (burn_hours)
Outputs : <plot_data>/real_initial_state_check<label>.csv  one row per network and simulation: n_cells, window, k*, silhouette k=2 and best, BIC(k=1), BIC(k*), cluster sizes
Usage   : source env.sh; python states_initial_method.py [--reps 0] [--networks ...] [--jobs 4]
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import subprocess
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
SIMS = {"old": ROOT / "simulation_data" / "real_networks_rule_model_12k", "new (or)": ROOT / "simulation_data" / "real_networks_rule_model_or_12k"}
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
WINDOW_FRAC, K_MAX, SIL_MIN, SIL_WEAK, N_INIT = 0.05, 6, 0.15, 0.25, 5


def features(path, n_genes, burn_hours):
    """per-cell trailing-window mean of every gene's mRNA (awk selects the rows first: the files have millions of rows)."""
    header = open(path).readline().strip().split(",")
    T = burn_hours + 1
    t_lo = T - max(1, int(round(WINDOW_FRAC * T)))
    cols = ["cell_id", "time_step"] + [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    fields = ",".join(f"${header.index(c) + 1}" for c in cols)
    out = subprocess.run(["awk", "-F,", "-v", "OFS=,", f"NR>1 && ${header.index('time_step') + 1}>={t_lo} {{print {fields}}}", str(path)], capture_output=True, text=True, check=True).stdout
    d = pd.read_csv(io.StringIO(out), header=None, names=cols)
    return d.groupby("cell_id")[cols[2:]].mean().to_numpy(), T - t_lo


def one(job):
    sim, net, rep = job
    folder = SIMS[sim] / net
    n_genes = len(pd.read_csv(folder / "gene_order.txt", sep="\t"))
    burn = json.load(open(folder / f"{net}_rep{rep}_metadata.json"))["burn_hours"]
    feats, window = features(folder / f"{net}_rep{rep}_before_division.csv", n_genes, burn)
    X = np.log1p(np.clip(feats, 0, None)); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    idx = np.random.RandomState(0).choice(len(X), min(4000, len(X)), replace=False)
    bics, sils, labs = [], [], {}
    for k in range(1, K_MAX + 1):
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=N_INIT, reg_covar=1e-4, random_state=0).fit(X)
        lab = gm.predict(X); labs[k] = lab; bics.append(gm.bic(X))
        sils.append(silhouette_score(X[idx], lab[idx]) if k >= 2 and len(np.unique(lab[idx])) > 1 else np.nan)
    sils = np.array(sils)
    k_sil = int(np.nanargmax(sils)) + 1 if np.isfinite(sils).any() else 1
    best = float(np.nanmax(sils)) if np.isfinite(sils).any() else np.nan
    k_star = k_sil if (k_sil >= 2 and best >= SIL_MIN and bics[k_sil - 1] < bics[0]) else 1
    sizes = np.sort(np.bincount(labs[k_star]) / len(X))[::-1]
    return dict(simulation=sim, network=net, rep=rep, n_cells=len(X), n_genes=n_genes, window_steps=window, k_star=k_star, best_silhouette_k=k_sil, best_silhouette=best, silhouette_k2=sils[1],
                bic_k1=bics[0], bic_kstar=bics[k_star - 1], weak=bool(k_star >= 2 and best < SIL_WEAK), cluster_sizes=" / ".join(f"{s * 100:.0f}%" for s in sizes))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reps", nargs="+", type=int, default=[0])
    p.add_argument("--networks", nargs="+", default=NETWORKS)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--label", default="")
    p.add_argument("--plot_data", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "plot_data"))
    a = p.parse_args()
    jobs = [(s, n, r) for n in a.networks for s in SIMS for r in a.reps]
    rows = []
    with mp.Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one, jobs):
            rows.append(r); print(r["simulation"], r["network"], "rep", r["rep"], "k* =", r["k_star"], f"silhouette {r['best_silhouette']:.2f}", r["cluster_sizes"], flush=True)
    pd.DataFrame(rows).sort_values(["network", "simulation", "rep"]).to_csv(Path(a.plot_data) / f"real_initial_state_check{a.label}.csv", index=False)


if __name__ == "__main__":
    main()
