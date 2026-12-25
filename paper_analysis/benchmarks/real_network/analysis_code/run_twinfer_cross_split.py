"""Directed TwINFER scores on the BEELINE cross-time split design for ANY clone number N (run_twinfer.py does the same for N = 12000, design cross_12000).

The first N clones of the seed-101010 permutation (clone ids in order of appearance, as in benchmarks/network_benchmarks/to_beeline/build_new_k_beeline_inputs.py) are split N/4 | N/4 | N/2:
  N/4 twin pairs at 1 h (unused here), N/4 twin pairs at 20 h (rho_s of twin_stats; S and z_rho_s as well) and N/2 cross clones (sister 1 at 1 h, sister 2 at 20 h:
  rho_cross_12 = Spearman(X at 1 h, Y at 20 h), rho_cross_21 = Spearman(Y at 1 h, X at 20 h)). Every cell used is in the BEELINE input simrep<k>_n<N>_twin_paired of the same split.
Division 200 h (EMT 600 h). Same output columns as run_twinfer.py design cross_12000: gene_1, gene_2, rho_cross_12, rho_cross_21, rho_s, rho, z_rho_s,
sigma_cross_12, sigma_cross_21, sigma_rho_s, sigma_dir_12, sigma_dir_21, z_rho_dag_minus_rho_s_12, z_rho_dag_minus_rho_s_21 (direction test, z = (|rho_cross| - |rho_s|) / jackknife standard error, benchmark_direction_scores of the package).
Output  : <output>/cross_<N>/<network>/<network>_rep<k>.csv
Usage   : python run_twinfer_cross_split.py --n_clones 12000 --simulation_folder <sim> --output <analysis_data>/twinfer_scores_<set> [--networks ...] [--reps ...] [--jobs 1]
"""
# %% Imports
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from run_twinfer import DIVISION, NETWORKS, SEED, T1, T2, FIGURE, pair_table, read_mrna
from twinfer.inference.covariance_decomposition_z_scores import twin_stats
from twinfer.inference.numerical_z_scores import benchmark_direction_scores


# %% Functions
def score_run(job):
    """Score one network replicate with TwINFER for a cross split of ``N`` clones; writes the score table of the job."""
    net, rep, path, n_genes, out_file, N = job
    pairs, table = pair_table(n_genes)
    d = read_mrna(path, n_genes, (T1, T2))
    order = np.random.default_rng(SEED).permutation(d.clone_id.unique())[:N]
    q = N // 4; twin_b, cross_ids = order[q:2 * q], order[2 * q:]
    d = d.sort_values(["time_step", "clone_id", "replicate"])
    at = {(t, r): d[(d.time_step == t) & (d.replicate == r)].set_index("clone_id").sort_index() for t in (T1, T2) for r in (1, 2)}
    cols = [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    with np.errstate(all="ignore"):
        R1 = np.column_stack([rankdata(at[(T1, 1)].loc[cross_ids][c]) for c in cols])
        R2 = np.column_stack([rankdata(at[(T2, 2)].loc[cross_ids][c]) for c in cols])
        R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
        C6 = R1.T @ R2 / len(cross_ids)
    Y = np.stack([at[(T2, r)].loc[twin_b][cols].to_numpy(float) for r in (1, 2)], axis=1)
    st = [twin_stats(Y[:, :, a], Y[:, :, b]) if Y[:, :, a].std() and Y[:, :, b].std() else dict(rho_s=np.nan, rho=np.nan, z_rho_s=np.nan) for a, b in pairs]
    split = table.copy()
    split["rho_cross_12"], split["rho_cross_21"] = [C6[a, b] for a, b in pairs], [C6[b, a] for a, b in pairs]
    split["rho_s"], split["rho"], split["z_rho_s"] = [s["rho_s"] for s in st], [s["rho"] for s in st], [s["z_rho_s"] for s in st]
    with np.errstate(all="ignore"):                                                  # direction test, as in run_twinfer.py
        for k, v in benchmark_direction_scores(R1, R2, Y, st, pairs, cross_ids, twin_b).items():
            split[k] = v
    out_file.parent.mkdir(parents=True, exist_ok=True); split.to_csv(out_file, index=False)
    return net, rep


# %% Main
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_clones", type=int, required=True); p.add_argument("--simulation_folder", required=True); p.add_argument("--output", required=True)
    p.add_argument("--networks", nargs="+", default=NETWORKS, choices=NETWORKS); p.add_argument("--reps", nargs="+", type=int, default=list(range(10))); p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args(); jobs = []
    for net in a.networks:
        n_genes = len(pd.read_csv(Path(a.simulation_folder) / net / "gene_order.txt", sep="\t"))
        for rep in a.reps:
            f = Path(a.output) / f"cross_{a.n_clones}" / net / f"{net}_rep{rep}.csv"
            if not f.exists():
                jobs.append((net, rep, Path(a.simulation_folder) / net / f"{net}_rep{rep}_div{DIVISION.get(net, 200)}_twins.csv", n_genes, f, a.n_clones))
    print(len(jobs), "runs to score", flush=True)
    with mp.Pool(a.jobs) as pool:
        for net, rep in pool.imap_unordered(score_run, jobs):
            print("done", net, rep, flush=True)
