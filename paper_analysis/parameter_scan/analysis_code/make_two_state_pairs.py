"""Choose the pairs of simulations that form the two-state systems of the parameter scan.

Makes  : pairs of different simulations of the same network whose protein levels differ
Input  : simulation_data/parameter_scan_minimal/<network>/df_row_*.csv.gz, one file per parameter set (all cells at 1 h after division)
Output : <output folder>/two_state_pairs_<network>.csv with columns file1, file2; an existing list is never overwritten
Design : random pairs are drawn and kept if, for both genes, the protein levels differ (Brunner-Munzel test, p < 0.01) and their ranges
         overlap (without overlap the test is undefined), until --n-pairs different pairs are found.
         The result depends on the seed and on the files present, not on the number of processes.
         The lists used for the figure are in input_folder/; this script draws new pairs with the same rule.
Run    : python3 make_two_state_pairs.py --out-dir DIR [--topologies X_Y X_to_Y ...] [--n-pairs 25000] [--seed 2025] [--jobs 8] [--simulation-dir DIR]
         A few CPU hours per network for 25,000 pairs.
"""
# %% Imports
import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from scipy.stats import brunnermunzel

# %% Settings
TOPOLOGIES = ["X_Y", "X_to_Y", "X_and_Y", "X_rep_Y"]
PROTEINS = ["gene_1_protein", "gene_2_protein"]
TIME_STEP = 1                       # hours after division
P_THRESHOLD = 0.01
BATCH = 500                         # candidate pairs drawn and tested together


# %% Functions
def read_proteins(path):
    """Protein levels of both genes in all cells at TIME_STEP."""
    table = pd.read_csv(path, usecols=["time_step"] + PROTEINS)
    return table.loc[table.time_step == TIME_STEP, PROTEINS].dropna()


def levels_differ(x, y):
    """True if x and y differ (Brunner-Munzel p < P_THRESHOLD) and their ranges overlap."""
    if len(x) == 0 or len(y) == 0:
        return False
    if x.max() < y.min() or y.max() < x.min():      # no overlap: the test is undefined
        return False
    if x.min() == x.max() == y.min() == y.max():    # the same constant value in both simulations
        return False
    return brunnermunzel(x, y).pvalue < P_THRESHOLD


def is_two_state(paths):
    """True if the two simulations differ in the protein levels of both genes."""
    first, second = (read_proteins(path) for path in paths)
    return all(levels_differ(first[protein].to_numpy(), second[protein].to_numpy()) for protein in PROTEINS)


def choose_pairs(folder, n_pairs, seed, pool):
    """Draw pairs of files of `folder` until n_pairs of them pass is_two_state; returns a sorted list of (file1, file2)."""
    files = sorted(f for f in os.listdir(folder) if f.startswith("df_row_") and f.endswith(".csv.gz"))
    n_possible = len(files) * (len(files) - 1) // 2
    rng = np.random.default_rng(seed)
    tested, kept = set(), []
    while len(kept) < n_pairs:
        if len(tested) == n_possible:
            raise ValueError(f"only {len(kept)} of the {n_possible} possible pairs in {folder} pass the rule")
        candidates = []
        while len(candidates) < BATCH and len(tested) < n_possible:
            i, j = sorted(rng.choice(len(files), 2, replace=False))
            if (i, j) not in tested:
                tested.add((i, j))
                candidates.append((files[i], files[j]))
        paths = [(os.path.join(folder, a), os.path.join(folder, b)) for a, b in candidates]
        passed = pool.map(is_two_state, paths, chunksize=5)
        kept += [pair for pair, ok in zip(candidates, passed) if ok]
    print(f"{folder}: {n_pairs} pairs from {len(files)} simulations, {len(tested)} pairs tested", flush=True)
    return sorted(kept[:n_pairs])


# %% Main
def main():
    """Command line: draw the pairs of every requested network and write one list per network."""
    parser = argparse.ArgumentParser(description="Choose the pairs of simulations that form the two-state systems.")
    parser.add_argument("--out-dir", required=True, help="folder for two_state_pairs_<topology>.csv")
    parser.add_argument("--topologies", nargs="+", default=TOPOLOGIES, choices=TOPOLOGIES)
    parser.add_argument("--n-pairs", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--simulation-dir", default=None,
                        help="default $TWINFER_PROJECT_ROOT/final_figure_data/parameter_scan/simulation_data/parameter_scan_minimal")
    args = parser.parse_args()
    simulation_dir = args.simulation_dir or os.path.join(
        os.environ["TWINFER_PROJECT_ROOT"], "final_figure_data", "parameter_scan", "simulation_data", "parameter_scan_minimal")

    os.makedirs(args.out_dir, exist_ok=True)
    outputs = {t: os.path.join(args.out_dir, f"two_state_pairs_{t}.csv") for t in args.topologies}
    existing = [path for path in outputs.values() if os.path.exists(path)]
    if existing:
        parser.error("these lists already exist, choose another --out-dir: " + ", ".join(existing))

    with mp.Pool(args.jobs) as pool:
        for topology, out in outputs.items():
            pairs = choose_pairs(os.path.join(simulation_dir, topology), args.n_pairs, args.seed, pool)
            pd.DataFrame(pairs, columns=["file1", "file2"]).to_csv(out, index=False)
            print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
