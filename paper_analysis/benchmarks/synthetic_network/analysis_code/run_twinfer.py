"""Score every gene pair of the synthetic-network simulations with TwINFER.

  t20_all     one time point (20 h), all twin pairs: z_rho_Delta
  directed    1 h and 20 h: z-score of |rho_dag| - |rho_s| in both directions, on the same cells as the other methods

Only mRNA counts are used. A pair with a gene without variance gets NaN. Existing output files are skipped.

Input     <simulation_folder>/<set>/df_*.csv, <cycle_simulation_folder>/cyclic_g<n>/df_*.csv
          <input_folder>/<set>/<network>.txt    (number of genes)
Output    <output>/<scheme>/<set>/<network>_replicate<k>.csv    one row per gene pair
Example   python3 run_analysis.py twinfer    (calls this script with the folders of the settings file)
"""
# %% Imports
import argparse
import itertools
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import rankdata

from twinfer.inference.analytical_z_scores import twin_stats
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import split_clones
from twinfer.inference.numerical_z_scores import benchmark_twin_cross_correlation_scores
# %% Settings
VARIANCE = "exact"    # standard deviations of the z-scores, see --variance; set in main() and inherited by the workers
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SCHEMES = ("t20_all", "directed")
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
FILE = re.compile(r"^df_(grn_.+?_network\d+)_replicate(\d+)_\d{8}_\d{6}_ncells_\d+_\1_replicate\2_[0-9a-fA-F]+\.csv$")


# %% Functions
def simulation_files(sim_dir, input_dir):
    """[(network, replicate, path, n_genes)] of one set; files of networks without a matrix in the input folder are ignored."""
    out = []
    for path in sorted(Path(sim_dir).glob("df_*.csv")):
        m = FILE.match(path.name)
        matrix = Path(input_dir) / f"{m.group(1)}.txt" if m else None
        if m and matrix.exists():
            out.append((m.group(1), int(m.group(2)), path, pd.read_csv(matrix, header=None).shape[0]))
    return out


def twin_cross_correlation_scores(table, genes, t1, t2, seed=101010, split=(1, 1, 2)):
    """rho_dag in both directions, rho_s and the z-scores of |rho_dag| - |rho_s| of every gene pair.

    The clones are split as in infer_with_twinfer with two time points: twin pairs at t1, twin pairs at t2 and cross clones
    (one sister at t1, the other at t2) in the ratio of split. rho_dag_xy is the Spearman correlation of X at t1 with Y at t2
    over the cross clones; rho_s comes from the twin pairs at t2. build_beeline_inputs.py uses the same split."""
    rng = np.random.RandomState(seed)
    _, twin_t2, cross = split_clones(sorted(table.clone_id.unique()), split, rng)
    sister_t1 = rng.randint(1, 3, len(cross))
    key = table.set_index(["clone_id", "replicate", "time_step"]).sort_index()
    x1 = key.loc[[(c, s, t1) for c, s in zip(cross, sister_t1)]][genes]
    x2 = key.loc[[(c, 3 - s, t2) for c, s in zip(cross, sister_t1)]][genes]
    with np.errstate(all="ignore"):
        R1 = np.column_stack([rankdata(x1[g].to_numpy(float)) for g in genes])
        R2 = np.column_stack([rankdata(x2[g].to_numpy(float)) for g in genes])
        R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
        C = R1.T @ R2 / len(cross)                                                     # C[x, y] = Spearman(x at t1, y at t2)
    X = np.stack([key.loc[[(c, r, t2) for c in twin_t2]][genes].to_numpy(float) for r in (1, 2)], axis=1)
    pairs = list(itertools.combinations(range(len(genes)), 2))
    st = [
        (
            twin_stats(X[:, :, a], X[:, :, b], variance=VARIANCE)
            if X[:, :, a].std() and X[:, :, b].std()
            else dict(rho_s=np.nan, rho=np.nan, z_rho_s=np.nan)
        )
        for a, b in pairs
    ]
    frame = pd.DataFrame(
        {
            "gene_x": [genes[a] for a, _ in pairs],
            "gene_y": [genes[b] for _, b in pairs],
            "rho_dag_xy": [C[a, b] for a, b in pairs],
            "rho_dag_yx": [C[b, a] for a, b in pairs],
            "rho_s": [q["rho_s"] for q in st],
            "rho": [q["rho"] for q in st],
            "z_rho_s": [q["z_rho_s"] for q in st],
        }
    )
    if VARIANCE == "exact":  # z = (|rho_dag| - |rho_s|) / jackknife standard error
        with np.errstate(all="ignore"):
            for k, v in benchmark_twin_cross_correlation_scores(R1, R2, X, st, pairs, cross, twin_t2).items():
                frame[k] = v  # xy = X at t1 with Y at t2
    return frame


def cycle_files(cycle_root, input_dir):
    """[(network, replicate, path, n_genes)] of the cycle networks, cycle_g<n> in <cycle_root>/cyclic_g<n>/."""
    out = []
    for n in (3, 4, 5, 6):
        for path in sorted((Path(cycle_root) / f"cyclic_g{n}").glob("df_*.csv")):
            m = re.search(rf"_cyclic_g{n}_replicate_(\d+)_[0-9a-fA-F]+\.csv$", path.name)
            if m and (Path(input_dir) / f"cycle_g{n}.txt").exists():
                out.append((f"cycle_g{n}", int(m.group(1)), path, n))
    return out


def score_one(job):
    """Score one simulation with every scheme whose output file is missing and write the tables."""
    network, replicate, path, n_genes, out_files, t1, t2 = job          # out_files: {scheme: path}, only the missing ones
    genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
    table = pd.read_csv(path, usecols=["time_step", "replicate", "clone_id"] + genes)
    for scheme, out_file in out_files.items():
        if scheme == "directed":
            scores = twin_cross_correlation_scores(table, genes, t1, t2)
        else:
            result = infer_with_twinfer(table[table.time_step == t2], genes, time_points=[t2], variance=VARIANCE, correction="none")
            scores = result[
                ["gene_x", "gene_y", "z_rho_Delta", "z_rho", "z_rho_s", "rho", "rho_s"] + (["low_expression"] if "low_expression" in result else [])
            ].copy()
        scores.insert(0, "gene_2", scores.pop("gene_y").str.replace("_mRNA", "", regex=False))
        scores.insert(0, "gene_1", scores.pop("gene_x").str.replace("_mRNA", "", regex=False))
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out_file, index=False)
    return network, replicate


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    parser.add_argument(
        "--simulation_folder",
        default=str(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data" / "network_configurations"),
    )
    parser.add_argument(
        "--cycle_simulation_folder",
        default=str(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data" / "network_configurations"),
        help="folder with cyclic_g3 ... cyclic_g6 (set cycle_networks)",
    )
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--output", default=str(FIGURE / "analysis_data" / "twinfer_scores"))
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--t1", type=int, default=1, help="first time point (h) of the scheme directed")
    parser.add_argument("--t2", type=int, default=20, help="time point (h) of t20_all, second time point of directed")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--variance", default="exact", choices=["exact", "normal_approximation"], help="standard deviations of the z-scores")
    parser.add_argument("--limit", type=int, default=None, help="only the first N simulations (test)")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    global VARIANCE
    VARIANCE = args.variance
    jobs = []
    for name in args.sets:
        files = cycle_files(args.cycle_simulation_folder, Path(args.input_folder) / name) if name == "cycle_networks" \
            else simulation_files(Path(args.simulation_folder) / name, Path(args.input_folder) / name)
        for network, replicate, path, n_genes in files:
            out_files = {s: Path(args.output) / s / name / f"{network}_replicate{replicate}.csv" for s in args.schemes}
            out_files = {s: f for s, f in out_files.items() if not f.exists()}
            if out_files:
                jobs.append((network, replicate, path, n_genes, out_files, args.t1, args.t2))
    jobs = jobs[:args.limit]
    print(f"{len(jobs)} simulations to score")
    if args.dry_run:
        return
    with mp.Pool(args.jobs) as pool:
        for network, replicate in pool.imap_unordered(score_one, jobs):
            print("done", network, replicate, flush=True)


# %% Main
if __name__ == "__main__":
    main()
