"""Run TwINFER on the synthetic-network simulations: one score per gene pair for every simulation.
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Every simulation file (6000 clones = twin pairs) is scored twice with twinfer.inference.covariance_decomposition_z_scores.infer_with_twinfer,
using only gene_<i>_mRNA:
  t20_all  one time point (20 h after the division), all 6000 twin pairs = 12,000 cells.   Score: z_rho_Delta (z-score of the correlation of the
           sister differences; called z_U in earlier files).
  t1_t20   two time points (1 h and 20 h), scenario "multiple_time_points" of the package: the clones are split at random (seed 101010, 1:1:2) into twin
           pairs measured at 1 h, twin pairs measured at 20 h and a cross group (one sister at 1 h, the other at 20 h, drawn per clone). Score: the twin
           cross-correlation of the cross group, rho_dag_xy = Spearman(X at 1 h, Y at 20 h) and rho_dag_yx; cc = the one with the larger |value|
           (ranked by |cc|); also gamma (= delta), z_dag_xy, z_dag_yx and the permutation p_delta. build_beeline_inputs.py rebuilds the cells of this split
           (it calls the package's own _split_clones), so every method sees the same 12,000 cells.
  directed  the directed score |rho_cross| - |rho_s| (compute_metrics.py), on the clone split of the package, i.e. the same 12,000 cells as the t1_t20 BEELINE inputs (RandomState(101010),
           _split_clones of the sorted clone ids 1 : 1 : 2; the sister of every cross clone measured at 1 h is drawn per clone, the other sister is measured at 20 h).
           rho_cross_12 = Spearman(X at 1 h, Y at 20 h) over the 3000 cross clones (= rho_dag_xy of the package), rho_cross_21 = Spearman(Y at 1 h, X at 20 h);
           rho_s of twin_stats on the 1500 twin pairs at 20 h (S and z_rho_s as well). Every cell used is in the BEELINE input of that split.
A gene pair where one gene has no variance has NaN scores (it counts as "no evidence" in compute_metrics.py).

Inputs  : <project>/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/<set>/df_<network>_rep<k>_<timestamp>_ncells_6000_..._<hash>.csv
          sets: six_gene_random_networks (15 topologies) and cycle_chain_autoreg_networks (48 topologies), 10 replicates each;
          cycle_networks: the pure cycles cycle_g3 ... cycle_g6 (4 networks, 10 replicates), from <project>/final_figure_data/benchmarks/synthetic_network/simulation_data/cyclic_g<n>/
          <input_folder>/<set>/<network>.txt  (only for the number of genes)
Outputs : <analysis_data>/twinfer_scores/t20_all/<set>/<network>_rep<k>.csv   gene_1, gene_2 (BEELINE names), z_rho_Delta, z_rho, z_rho_s, S, rho_s
          <analysis_data>/twinfer_scores/directed/<set>/<network>_rep<k>.csv   gene_1, gene_2, rho_cross_12, rho_cross_21, rho_s, S, z_rho_s
          <analysis_data>/twinfer_scores/t1_t20/<set>/<network>_rep<k>.csv    gene_1, gene_2, cc, cc_12, cc_21, gamma, z_dag_xy, z_dag_yx, p_delta
Usage   : source env.sh; python run_twinfer.py [--schemes t20_all t1_t20] [--sets ...] [--jobs 8] [--limit N] [--dry_run]
          resumable: a simulation whose output files exist is skipped
Requires: numpy, pandas, twinfer
Runtime : about 10 s per simulation file and scheme with 8 parallel jobs (630 files), mostly reading the csv
"""
import argparse
import itertools
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import rankdata

# from twinfer.inference.covariance_decomposition_z_scores import _split_clones, infer_with_twinfer, twin_stats   # [2026-11-18 replaced: + sandwich SD]
# from twinfer.inference.covariance_decomposition_z_scores import _sandwich_sd_of_correlation, _split_clones, infer_with_twinfer, twin_stats   # [2026-11-19 replaced: package SD for low-expressed genes]
# from twinfer.inference.covariance_decomposition_z_scores import MIN_EXPRESSED_FRACTION, _sandwich_sd_of_correlation, expressed_fraction, _split_clones, infer_with_twinfer, twin_stats   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
# from twinfer.inference.covariance_decomposition_z_scores import MIN_EXPRESSED_FRACTION, _sandwich_sd_of_correlation, expressed_fraction, _split_clones, infer_with_twinfer, twin_stats, jackknife_covariance_rho_dag_rho_s, z_dir   # [2026-11-22] + exact direction test      [2026-12-03 replaced: sandwich removed]
from twinfer.inference.covariance_decomposition_z_scores import _split_clones, infer_with_twinfer, twin_stats, jackknife_covariance_rho_dag_rho_s, z_dir
# VARIANCE = "sandwich"   # [2026-11-18] variance of the z-scores (twinfer option; --variance); set in main(), inherited by the workers   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
VARIANCE = "exact"      # [2026-11-22] variance of the z-scores (twinfer option; --variance: exact / package; [2026-12-03] sandwich removed); set in main(), inherited by the workers
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SCHEMES = ("t20_all", "t1_t20", "directed")
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
FILE = re.compile(r"^df_(grn_.+?_rep\d+)_rep(\d+)_\d{8}_\d{6}_ncells_\d+_\1_rep\2_[0-9a-fA-F]+\.csv$")


def simulation_files(sim_dir, input_dir):
    """[(network, replicate, path, n_genes)] of one set; files of networks without a matrix in the input folder are ignored."""
    out = []
    for path in sorted(Path(sim_dir).glob("df_*.csv")):
        m = FILE.match(path.name)
        matrix = Path(input_dir) / f"{m.group(1)}.txt" if m else None
        if m and matrix.exists():
            out.append((m.group(1), int(m.group(2)), path, pd.read_csv(matrix, header=None).shape[0]))
    return out


# def direction_test(R1, R2, st, pairs):   # [2026-11-19 replaced: package SD for low-expressed genes]
# def direction_test(R1, R2, st, pairs, low_gene=None):      [2026-12-03 removed: sandwich direction test]
    # """[2026-11-18] Sandwich SDs of rho_cross (both directions, cross clones = units) and z_dir = (|rho_cross| - |rho_s|) / sqrt(sd_cross^2 + sigma_rho_s^2)."""
    # # out = {k: [] for k in ("sigma_cross_12", "sigma_cross_21", "sigma_C", "z_dir_12", "z_dir_21", "low_expression")}   # [2026-11-18 renamed: C -> rho_s]
    # out = {k: [] for k in ("sigma_cross_12", "sigma_cross_21", "sigma_rho_s", "z_dir_12", "z_dir_21", "low_expression")}
    # for (a, b), q in zip(pairs, st):
        # # sd12, sd21 = (_sandwich_sd_of_correlation(R1[:, a], R2[:, b]), _sandwich_sd_of_correlation(R1[:, b], R2[:, a])) if np.isfinite(q.get("C", np.nan)) else (np.nan, np.nan)   # [2026-11-18 renamed: C -> rho_s]
        # sd12, sd21 = (_sandwich_sd_of_correlation(R1[:, a], R2[:, b]), _sandwich_sd_of_correlation(R1[:, b], R2[:, a])) if np.isfinite(q.get("rho_s", np.nan)) else (np.nan, np.nan)
        # if low_gene is not None and (low_gene[a] or low_gene[b]) and np.isfinite(sd12):   # [2026-11-19] gene in < 5% of the cross cells: package SD
            # sd12 = sd21 = 1 / np.sqrt(len(R1) - 1)
        # # sc, c = q.get("sigma_C", np.nan), abs(q.get("C", np.nan))   # [2026-11-18 renamed: C -> rho_s]
        # sc, c = q.get("sigma_rho_s", np.nan), abs(q.get("rho_s", np.nan))
        # r12, r21 = (R1[:, a] * R2[:, b]).mean(), (R1[:, b] * R2[:, a]).mean()
        # # out["sigma_cross_12"].append(sd12); out["sigma_cross_21"].append(sd21); out["sigma_C"].append(sc)   # [2026-11-18 renamed: C -> rho_s]
        # out["sigma_cross_12"].append(sd12); out["sigma_cross_21"].append(sd21); out["sigma_rho_s"].append(sc)
        # out["z_dir_12"].append((abs(r12) - c) / np.sqrt(sd12 ** 2 + sc ** 2)); out["z_dir_21"].append((abs(r21) - c) / np.sqrt(sd21 ** 2 + sc ** 2))
        # out["low_expression"].append(q.get("low_expression", True))
    # return out


def direction_test_exact(R1, R2, st, pairs, cross_ids, twin_ids):
    """[2026-11-22] variance="exact": exact re-pairing SD of rho_cross (standardised ranks of the m cross clones: 1 / sqrt(m - 1)), package SD of
    rho_s (twin_stats), delete-one-clone jackknife covariance of the two (0: the cross clones and the twin pairs at t2 are different clones and
    are ranked separately, so the covariance term vanishes; jackknife_covariance_rho_dag_rho_s checks this) and
    z_dir = (|rho_cross| - |rho_s|) / sqrt(sd_cross^2 + sigma_rho_s^2 - 2 sign sign cov) (package z_dir)."""
    m = len(R1); sd = 1 / np.sqrt(m - 1); cov = jackknife_covariance_rho_dag_rho_s(cross_ids, None, twin_ids, None)
    out = {k: [] for k in ("sigma_cross_12", "sigma_cross_21", "sigma_rho_s", "cov_dir_12", "cov_dir_21", "z_dir_12", "z_dir_21")}
    for (a, b), q in zip(pairs, st):
        sc, rs = q.get("sigma_rho_s", np.nan), q.get("rho_s", np.nan)
        r12, r21 = (R1[:, a] * R2[:, b]).mean(), (R1[:, b] * R2[:, a]).mean()
        out["sigma_cross_12"].append(sd); out["sigma_cross_21"].append(sd); out["sigma_rho_s"].append(sc)
        out["cov_dir_12"].append(cov); out["cov_dir_21"].append(cov)
        out["z_dir_12"].append(z_dir(r12, rs, sd, sc, cov)); out["z_dir_21"].append(z_dir(r21, rs, sd, sc, cov))
    return out


def directed_scores(table, genes, t1, t2, seed=101010, split=(1, 1, 2)):
    """rho_cross (both directions) of the cross clones and rho_s (of the twin pairs at t2) for every gene pair, on the clone split of the package (infer_with_twinfer, multiple_time_points):
    RandomState(seed), _split_clones of the sorted clone ids (1500 twins at t1 | 1500 twins at t2 | 3000 cross), the sister of every cross clone measured at t1 drawn with rng.randint(1, 3), the other at t2.
    These are exactly the cells of the package-split BEELINE inputs (build_beeline_inputs.py cells_of_scheme)."""
    rng = np.random.RandomState(seed)
    twin_a, twin_b, cross = _split_clones(sorted(table.clone_id.unique()), split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    key = table.set_index(["clone_id", "replicate", "time_step"]).sort_index()
    x1 = key.loc[[(c, s, t1) for c, s in zip(cross, sister_a)]][genes]
    x2 = key.loc[[(c, 3 - s, t2) for c, s in zip(cross, sister_a)]][genes]
    with np.errstate(all="ignore"):
        R1 = np.column_stack([rankdata(x1[g].to_numpy(float)) for g in genes])
        R2 = np.column_stack([rankdata(x2[g].to_numpy(float)) for g in genes])
        R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
        C = R1.T @ R2 / len(cross)                                                     # C[x, y] = Spearman(x at t1, y at t2)
    X = np.stack([key.loc[[(c, r, t2) for c in twin_b]][genes].to_numpy(float) for r in (1, 2)], axis=1)
    pairs = list(itertools.combinations(range(len(genes)), 2))
    # st = [twin_stats(X[:, :, a], X[:, :, b]) if X[:, :, a].std() and X[:, :, b].std() else dict(C=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]   # [2026-11-18 replaced: variance]
    # st = [twin_stats(X[:, :, a], X[:, :, b], variance=VARIANCE, warn=False) if X[:, :, a].std() and X[:, :, b].std() else dict(C=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]   # [2026-11-18 renamed: C -> rho_s]
    st = [twin_stats(X[:, :, a], X[:, :, b], variance=VARIANCE, warn=False) if X[:, :, a].std() and X[:, :, b].std() else dict(rho_s=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]
    # return pd.DataFrame({... "C", "S", "z_rho_s"})   # [2026-11-18 replaced: + the sandwich direction test]
    frame = pd.DataFrame({"gene_x": [genes[a] for a, _ in pairs], "gene_y": [genes[b] for _, b in pairs], "rho_cross_12": [C[a, b] for a, b in pairs], "rho_cross_21": [C[b, a] for a, b in pairs],
                          # "C": [q["C"] for q in st], "S": [q["S"] for q in st], "z_rho_s": [q["z_rho_s"] for q in st]})   # [2026-11-18 renamed: C -> rho_s]
                          "rho_s": [q["rho_s"] for q in st], "S": [q["S"] for q in st], "z_rho_s": [q["z_rho_s"] for q in st]})
    # if VARIANCE == "sandwich":      [2026-12-03 removed: sandwich variance]
        # with np.errstate(all="ignore"):
            # # for k, v in direction_test(R1, R2, st, pairs).items():   # [2026-11-19 replaced: package SD for low-expressed genes]
            # low_gene = (expressed_fraction(x1.to_numpy(float)) < MIN_EXPRESSED_FRACTION) | (expressed_fraction(x2.to_numpy(float)) < MIN_EXPRESSED_FRACTION)
            # for k, v in direction_test(R1, R2, st, pairs, low_gene).items():
                # frame[k] = v
    if VARIANCE == "exact":                                         # [2026-11-22] exact direction test (package z_dir)
        with np.errstate(all="ignore"):
            for k, v in direction_test_exact(R1, R2, st, pairs, cross, twin_b).items():
                frame[k] = v
    return frame


# [2026-11-09 replaced: the clone split of the old BEELINE inputs (default_rng(101010) permutation, 1500 | 1500 | 3000, sister 1 at t1); kept for reference]
# def directed_scores_old_split(table, genes, t1, t2):
#     """rho_cross (both directions) of the cross clones and rho_s (C of the twin pairs at t2) for every gene pair; the groups are those of the old BEELINE inputs."""
#     order = np.random.default_rng(101010).permutation(table.clone_id.unique())      # ids in order of appearance in the whole file
#     twin_b, cross = order[1500:3000], order[3000:]
#     at = {(t, r): table[(table.time_step == t) & (table.replicate == r)].set_index("clone_id").sort_index() for t in (t1, t2) for r in (1, 2)}
#     with np.errstate(all="ignore"):
#         R1 = np.column_stack([rankdata(at[(t1, 1)].loc[cross][g]) for g in genes])
#         R2 = np.column_stack([rankdata(at[(t2, 2)].loc[cross][g]) for g in genes])
#         R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
#         C = R1.T @ R2 / len(cross)                                                     # C[x, y] = Spearman(x at t1, y at t2)
#     X = np.stack([at[(t2, r)].loc[twin_b][genes].to_numpy(float) for r in (1, 2)], axis=1)
#     pairs = list(itertools.combinations(range(len(genes)), 2))
#     st = [twin_stats(X[:, :, a], X[:, :, b]) if X[:, :, a].std() and X[:, :, b].std() else dict(C=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]
#     return pd.DataFrame({"gene_x": [genes[a] for a, _ in pairs], "gene_y": [genes[b] for _, b in pairs], "rho_cross_12": [C[a, b] for a, b in pairs], "rho_cross_21": [C[b, a] for a, b in pairs],
#                          "C": [q["C"] for q in st], "S": [q["S"] for q in st], "z_rho_s": [q["z_rho_s"] for q in st]})
#
#
#


def cycle_files(cycle_root, input_dir):
    """[(network, replicate, path, n_genes)] of the pure cycles: <cycle_root>/cyclic_g<n>/df_..._ncells_6000_cyclic_g<n>_rep_<k>_<hash>.csv (made by simulate_cyclic_networks.py), network = cycle_g<n>
    (the name of its matrix <input_dir>/cycle_g<n>.txt)."""
    out = []
    for n in (3, 4, 5, 6):
        for path in sorted((Path(cycle_root) / f"cyclic_g{n}").glob("df_*.csv")):
            m = re.search(rf"_cyclic_g{n}_rep_(\d+)_[0-9a-fA-F]+\.csv$", path.name)
            if m and (Path(input_dir) / f"cycle_g{n}.txt").exists():
                out.append((f"cycle_g{n}", int(m.group(1)), path, n))
    return out


def score_one(job):
    network, replicate, path, n_genes, out_files, t1, t2 = job          # out_files: {scheme: path}, only the missing ones
    genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
    table = pd.read_csv(path, usecols=["time_step", "replicate", "clone_id"] + genes)
    for scheme, out_file in out_files.items():
        if scheme == "directed":
            scores = directed_scores(table, genes, t1, t2)
        elif scheme == "t20_all":
            # result = infer_with_twinfer(table[table.time_step == t2], genes, time_points=[t2])   # [2026-11-18 replaced: variance]
            result = infer_with_twinfer(table[table.time_step == t2], genes, time_points=[t2], variance=VARIANCE)
            # scores = result[["gene_x", "gene_y", "z_rho_Delta", "z_rho", "z_rho_s", "S", "C"] + (["low_expression"] if "low_expression" in result else [])].copy()   # [2026-11-18: + low_expression]   # [2026-11-18 renamed: C -> rho_s]
            scores = result[["gene_x", "gene_y", "z_rho_Delta", "z_rho", "z_rho_s", "S", "rho_s"] + (["low_expression"] if "low_expression" in result else [])].copy()   # [2026-11-18: + low_expression]
        else:
            # result = infer_with_twinfer(table[table.time_step.isin([t1, t2])], genes, time_points=[t1, t2])   # [2026-11-18 replaced: variance]
            result = infer_with_twinfer(table[table.time_step.isin([t1, t2])], genes, time_points=[t1, t2], variance=VARIANCE)
            scores = result[["gene_x", "gene_y", "rho_dag_xy", "rho_dag_yx", "z_dag_xy", "z_dag_yx", "delta", "p_delta"]].copy()
            scores["cc"] = np.where(scores.rho_dag_xy.abs() >= scores.rho_dag_yx.abs(), scores.rho_dag_xy, scores.rho_dag_yx)
            scores = scores.rename(columns={"rho_dag_xy": "cc_12", "rho_dag_yx": "cc_21", "delta": "gamma"})
            scores = scores[["gene_x", "gene_y", "cc", "cc_12", "cc_21", "gamma", "z_dag_xy", "z_dag_yx", "p_delta"]]
        scores.insert(0, "gene_2", scores.pop("gene_y").str.replace("_mRNA", "", regex=False))
        scores.insert(0, "gene_1", scores.pop("gene_x").str.replace("_mRNA", "", regex=False))
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out_file, index=False)
    return network, replicate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "network_configurations_6k_clones"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data" / "network_configurations_6k_clones"))
    # parser.add_argument("--cycle_simulation_folder", default=str(ROOT / "simulation_data" / "synthetic_network"), help="folder with cyclic_g3 ... cyclic_g6 (set cycle_networks)")   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--cycle_simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data"), help="folder with cyclic_g3 ... cyclic_g6 (set cycle_networks)")
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--output", default=str(FIGURE / "analysis_data" / "twinfer_scores"))
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--t1", type=int, default=1, help="first time point of the t1_t20 scheme")
    parser.add_argument("--t2", type=int, default=20, help="the time point of t20_all and the second one of t1_t20")
    parser.add_argument("--jobs", type=int, default=8)
    # parser.add_argument("--variance", default="sandwich", choices=["sandwich", "package"], help="[2026-11-18] standard deviations of the z-scores (twinfer variance option)")   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # parser.add_argument("--variance", default="exact", choices=["exact", "sandwich", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = new package default)")      [2026-12-03 replaced: sandwich removed]
    parser.add_argument("--variance", default="exact", choices=["exact", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = package default)")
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
            out_files = {s: Path(args.output) / s / name / f"{network}_rep{replicate}.csv" for s in args.schemes}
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


if __name__ == "__main__":
    main()
