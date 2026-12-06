"""Pair-level multi-state call: do the two genes of a pair sit in two joint states?

For every gene pair, a 2-component Gaussian mixture (full covariance, 3 starts) is fitted to the joint raw protein of the two genes at 20 h in the 12,000 cells of the 6,000-clone design
(each gene divided by its SD). The pair is multi-state when
  D_pair   the Mahalanobis distance between the two component means (pooled within-component covariance) is >= D_PAIR (2.4, the cut-off of the single-gene shoulder rule), and
  w_min    the smaller component holds >= W_MIN (10%) of the cells.
Also recorded: rho_all (Spearman of the two proteins over all cells) and rho_within (weight-averaged Spearman inside the two components): rho_within << rho_all means the states explain the correlation.
This replaces "both genes bimodal" (classify_states_and_scenarios.py), which misses pairs driven by a shared two-state axis through genes that look unimodal on their own.

Inputs  : same cells as classify_states_and_scenarios.py (--kind synthetic|real)
Outputs : <analysis_data>/pair_states[_t<time>]/<set>/<network>_rep<k>.csv   gene_1, gene_2, D_pair, w_min, rho_all, rho_within, multi_state_pair
          <plot_data>/<kind>_pair_multistate.csv  (--combine)
Usage   : source env.sh; python classify_pair_states.py --kind synthetic|real [--time 20] [--jobs 4] [--limit N] [--shards S --task i] [--dry_run] [--combine]
Requires: numpy, pandas, scipy, scikit-learn, twinfer
"""
import argparse
import itertools
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).parent))
from classify_states_and_scenarios import BENCH, jobs_real, jobs_synthetic
from states_common import read_protein

D_PAIR, W_MIN = 2.4, 0.10


def pair_call(x, y):
    """dict D_pair, w_min, rho_all, rho_within, multi_state_pair for two protein vectors."""
    if x.std() == 0 or y.std() == 0:
        return dict(D_pair=np.nan, w_min=np.nan, rho_all=np.nan, rho_within=np.nan, multi_state_pair=False)
    z = np.column_stack([x / x.std(), y / y.std()])
    m = GaussianMixture(2, covariance_type="full", n_init=3, max_iter=100, random_state=0).fit(z)
    lab = m.predict(z)
    pooled = (m.weights_[0] * m.covariances_[0] + m.weights_[1] * m.covariances_[1])
    diff = m.means_[0] - m.means_[1]
    D = float(np.sqrt(diff @ np.linalg.solve(pooled, diff)))
    w = float(m.weights_.min())
    within = 0.0
    for k in (0, 1):
        s = lab == k
        r = spearmanr(z[s, 0], z[s, 1])[0] if s.sum() > 3 else np.nan
        within += s.mean() * r
    return dict(D_pair=D, w_min=w, rho_all=float(spearmanr(z[:, 0], z[:, 1])[0]), rho_within=within, multi_state_pair=bool(D >= D_PAIR and w >= W_MIN))


def run_one(job):
    kind, s, net, rep, path, n, out_file, time = job
    d = read_protein(path, n, t=time)
    genes = [f"gene_{i + 1}" for i in range(n)]
    P = {g: d[f"{g}_protein"].to_numpy(float) for g in genes}
    rows = [dict(set=s, network=net, rep=rep, gene_1=a, gene_2=b, **pair_call(P[a], P[b])) for a, b in itertools.combinations(genes, 2)]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_file, index=False)
    return net, rep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["synthetic", "real"], required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--time", type=int, default=20, help="time_step to read (20 = default; others write to pair_states_t<time>)")
    parser.add_argument("--shards", type=int, default=1, help="split the runs into this many shards (SLURM array); this process does the runs of shard --task")
    parser.add_argument("--task", type=int, default=0, help="shard index 0 ... shards-1")
    parser.add_argument("--simulation_folder", default=None, help="real networks: folder of the rule-model simulations (default real_networks_rule_model_12k)")
    parser.add_argument("--label", default="", help="appended to the output names (pair_states_<label>, ..._<label>.csv)")
    parser.add_argument("--networks", nargs="+", default=None, help="only these networks")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    base = BENCH / f"{args.kind}_network"
    tag = ("" if args.time == 20 else f"_t{args.time}") + (f"_{args.label}" if args.label else "")
    if args.combine:
        files = sorted((base / "analysis_data" / f"pair_states{tag}").glob("*/*.csv"))
        pd.concat([pd.read_csv(f) for f in files]).to_csv(base / "plot_data" / f"{args.kind}_pair_multistate{tag}.csv", index=False)
        print(len(files), "files combined")
        return
    runs = (jobs_synthetic if args.kind == "synthetic" else jobs_real)(args)
    jobs = []
    for s, net, rep, path, n, _ in runs:
        out = base / "analysis_data" / f"pair_states{tag}" / s / f"{net}_rep{rep}.csv"
        if not out.exists() and (args.networks is None or net in args.networks):
            jobs.append((args.kind, s, net, rep, path, n, out, args.time))
    jobs = jobs[args.task::args.shards][: args.limit]
    print(f"{len(jobs)} runs to classify")
    if args.dry_run:
        return
    with mp.Pool(args.jobs) as pool:
        for net, rep in pool.imap_unordered(run_one, jobs):
            print("done", net, rep, flush=True)


if __name__ == "__main__":
    main()
