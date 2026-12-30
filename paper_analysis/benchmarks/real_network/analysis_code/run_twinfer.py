"""Score every gene pair of the real-network simulations with TwINFER.

  same_time         one time point (20 h), both sisters of all 12,000 clones: z_rho_Delta
  two_time_points   1 h and 20 h: z-score of |rho_dag| - |rho_s| in both directions, on the same cells as the other methods.
                    The clones are split into 3,000 twin pairs at 1 h, 3,000 twin pairs at 20 h (rho_s) and 6,000 cross clones
                    with one sister at 1 h and the other at 20 h (rho_dag).

Only mRNA counts are used. A pair with a gene without variance gets NaN. A run whose two output files exist is skipped.

Input     <simulation_folder>/<network>/<network>_replicate<k>_div<T>_twins.csv and gene_order.txt
Output    <output>/{same_time,two_time_points}/<network>/<network>_replicate<k>.csv    one row per gene pair
Example   source env.sh; python3 run_twinfer.py --networks mCAD VSC --jobs 4
"""
# %% Imports
import argparse
import io
import itertools
import multiprocessing as mp
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from twinfer.inference.analytical_z_scores import twin_stats
from twinfer.inference.numerical_z_scores import benchmark_twin_cross_correlation_scores
from twinfer.utils.paths import get_data_root
# %% Settings
VARIANCE = "exact"    # standard deviations of the z-scores, see --variance; set in main() and inherited by the workers


# %% Run
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DIVISION = {"EMT": 600}                      # default 200 h
T1, T2, SEED = 1, 20, 101010
N_CLONES = 12000


def read_mrna(path, n_genes, times):
    """clone_id, replicate, time_step and the mRNA of every gene for the given time steps (awk selects first: the files are large)."""
    header = open(path).readline().strip().split(",")
    keep = ["time_step", "clone_id", "replicate"] + [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    fields = ",".join(f"${header.index(c) + 1}" for c in keep)
    condition = " || ".join(f"${header.index('time_step') + 1}=={t}" for t in times)
    out = subprocess.run(
        ["awk", "-F,", "-v", "OFS=,", f"NR>1 && ({condition}) {{print {fields}}}", str(path)], capture_output=True, text=True, check=True
    ).stdout
    return pd.read_csv(io.StringIO(out), header=None, names=keep)


def pair_table(n_genes):
    """All gene pairs (i < j) of ``n_genes`` genes as index pairs and as a table with the columns gene_1 and gene_2."""
    pairs = list(itertools.combinations(range(n_genes), 2))
    return pairs, pd.DataFrame({"gene_1": [f"gene_{a + 1}" for a, _ in pairs], "gene_2": [f"gene_{b + 1}" for _, b in pairs]})


def score_run(job):
    """Score one simulation in both designs and write the two tables."""
    net, replicate, path, n_genes, files = job
    pairs, table = pair_table(n_genes)
    d = read_mrna(path, n_genes, (T1, T2))
    order = np.random.default_rng(SEED).permutation(d.clone_id.unique())[:N_CLONES]          # the same clones as in build_beeline_inputs.py
    quarter = N_CLONES // 4
    twin_t2, cross_ids = order[quarter:2 * quarter], order[2 * quarter:]
    d = d.sort_values(["time_step", "clone_id", "replicate"])
    at = {(t, r): d[(d.time_step == t) & (d.replicate == r)].set_index("clone_id").sort_index() for t in (T1, T2) for r in (1, 2)}
    cols = [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    X = np.stack([at[(T2, r)][cols].to_numpy(float) for r in (1, 2)], axis=1)        # clones x sister x genes at 20 h
    same = table.copy()
    stats = [
        (
            twin_stats(X[:, :, a], X[:, :, b], variance=VARIANCE)
            if X[:, :, a].std() and X[:, :, b].std()
            else dict(z_rho=np.nan, z_rho_s=np.nan, z_rho_Delta=np.nan)
        )
        for a, b in pairs
    ]
    for z in ("z_rho_Delta", "z_rho", "z_rho_s"):
        same[z] = [s[z] for s in stats]
    with np.errstate(all="ignore"):                                                  # rho_dag, on the cells the other methods get
        R1 = np.column_stack([rankdata(at[(T1, 1)].loc[cross_ids][c]) for c in cols])
        R2 = np.column_stack([rankdata(at[(T2, 2)].loc[cross_ids][c]) for c in cols])
        R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
        C12 = R1.T @ R2 / len(cross_ids)
    Y = np.stack([at[(T2, r)].loc[twin_t2][cols].to_numpy(float) for r in (1, 2)], axis=1)      # twin pairs at 20 h (rho_s)
    st = [
        (
            twin_stats(Y[:, :, a], Y[:, :, b], variance=VARIANCE)
            if Y[:, :, a].std() and Y[:, :, b].std()
            else dict(rho_s=np.nan, rho=np.nan, z_rho_s=np.nan)
        )
        for a, b in pairs
    ]
    split = table.copy()
    split["rho_dag_xy"], split["rho_dag_yx"] = [C12[a, b] for a, b in pairs], [C12[b, a] for a, b in pairs]
    split["rho_s"], split["rho"], split["z_rho_s"] = [q["rho_s"] for q in st], [q["rho"] for q in st], [q["z_rho_s"] for q in st]
    if VARIANCE == "exact":  # z = (|rho_dag| - |rho_s|) / jackknife standard error
        with np.errstate(all="ignore"):
            for k, v in benchmark_twin_cross_correlation_scores(R1, R2, Y, st, pairs, cross_ids, twin_t2).items():
                split[k] = v  # xy = X at 1 h with Y at 20 h
    for design, frame in (("same_time", same), ("two_time_points", split)):
        files[design].parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(files[design], index=False)
    return net, replicate


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--networks", nargs="+", default=NETWORKS, choices=NETWORKS)
    parser.add_argument("--replicates", nargs="+", type=int, default=list(range(10)))
    parser.add_argument(
        "--simulation_folder",
        default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks"),
    )
    parser.add_argument("--output", default=str(FIGURE / "analysis_data" / "twinfer_scores"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    global VARIANCE
    VARIANCE = args.variance
    jobs = []
    for net in args.networks:
        n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
        for replicate in args.replicates:
            files = {d: Path(args.output) / d / net / f"{net}_replicate{replicate}.csv" for d in ("same_time", "two_time_points")}
            if not all(f.exists() for f in files.values()):
                jobs.append((net, replicate, Path(args.simulation_folder) / net / f"{net}_replicate{replicate}_div{DIVISION.get(net, 200)}_twins.csv", n_genes, files))
    print(f"{len(jobs)} runs to score")
    if args.dry_run:
        return
    with mp.Pool(args.jobs) as pool:
        for net, replicate in pool.imap_unordered(score_run, jobs):
            print("done", net, replicate, flush=True)


# %% Main
if __name__ == "__main__":
    main()
