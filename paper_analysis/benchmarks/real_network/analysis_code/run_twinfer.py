"""Run TwINFER on the real-network rule-model simulations: one score per gene pair for every network and replicate.
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Every simulation (12,000 clones = twin pairs, mRNA only) is scored in the two designs of the BEELINE comparison (division at 200 h; EMT at 600 h, where the 200 h population is still switching):
  same_time    both sisters of all 12,000 clones at 20 h after the division. Scores: z_rho_Delta and z_rho from twinfer.inference.covariance_decomposition_z_scores.twin_stats.
  cross_12000  the directed cross-time design. The 12,000 clones (the seed-101010 permutation of the clone ids, in order of appearance, as in benchmarks/network_benchmarks/to_beeline/build_new_k_beeline_inputs.py)
               are split N/4 | N/4 | N/2 = 3,000 | 3,000 | 6,000:
               3,000 twin pairs at 1 h (not used here), 3,000 twin pairs at 20 h (rho_s of twin_stats; S and z_rho_s as well) and 6,000 cross clones (sister 1 at 1 h, sister 2 at 20 h):
               rho_cross_12 = Spearman(X at 1 h, Y at 20 h), rho_cross_21 = Spearman(Y at 1 h, X at 20 h). Every cell used is in the BEELINE input of the same split.
A gene pair with a constant gene has NaN scores (it counts as "no evidence" in compute_metrics.py).

Inputs  : <project>/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/<network>/<network>_rep<k>_div<T>_twins.csv  and  gene_order.txt
Outputs : <analysis_data>/twinfer_scores/same_time/<network>/<network>_rep<k>.csv     gene_1, gene_2 (gene_<i>), z_rho_Delta, z_rho
          <analysis_data>/twinfer_scores/cross_12000/<network>/<network>_rep<k>.csv   gene_1, gene_2, rho_cross_12, rho_cross_21, rho_s, S, z_rho_s
Usage   : source env.sh; python run_twinfer.py [--networks mCAD VSC ...] [--reps 0 1 ...] [--jobs 4] [--dry_run]
          resumable: a run whose two output files exist is skipped
Requires: numpy, pandas, scipy, twinfer
Runtime : seconds for small networks; the 36-gene Pluripotent files (0.5 GB each) take about a minute per replicate
"""
import argparse
import io
import itertools
import multiprocessing as mp
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# from twinfer.inference.covariance_decomposition_z_scores import twin_stats   # [2026-11-18 replaced: + sandwich SD]
# from twinfer.inference.covariance_decomposition_z_scores import _sandwich_sd_of_correlation, twin_stats   # [2026-11-19 replaced: package SD for low-expressed genes]
# from twinfer.inference.covariance_decomposition_z_scores import MIN_EXPRESSED_FRACTION, _sandwich_sd_of_correlation, expressed_fraction, twin_stats   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
# from twinfer.inference.covariance_decomposition_z_scores import MIN_EXPRESSED_FRACTION, _sandwich_sd_of_correlation, expressed_fraction, twin_stats, jackknife_covariance_rho_dag_rho_s, z_dir   # [2026-11-22] + exact direction test      [2026-12-03 replaced: sandwich removed]
from twinfer.inference.covariance_decomposition_z_scores import twin_stats, jackknife_covariance_rho_dag_rho_s, z_dir
# VARIANCE = "sandwich"   # [2026-11-18] variance of the z-scores (twinfer option; --variance); set in main(), inherited by the workers   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
VARIANCE = "exact"      # [2026-11-22] variance of the z-scores (twinfer option; --variance: exact / package; [2026-12-03] sandwich removed); set in main(), inherited by the workers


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
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DIVISION = {"EMT": 600}                      # default 200 h
T1, T2, SEED = 1, 20, 101010
N_CLONES = 12000                             # clones of the cross-time design, split N/4 | N/4 | N/2 [2026-11-11 changed: was 6000, split 1500 | 1500 | 3000]


def read_mrna(path, n_genes, times):
    """clone_id, replicate, time_step and the mRNA of every gene for the given time steps (awk selects first: the files are large)."""
    header = open(path).readline().strip().split(",")
    keep = ["time_step", "clone_id", "replicate"] + [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    fields = ",".join(f"${header.index(c) + 1}" for c in keep)
    condition = " || ".join(f"${header.index('time_step') + 1}=={t}" for t in times)
    out = subprocess.run(["awk", "-F,", "-v", "OFS=,", f"NR>1 && ({condition}) {{print {fields}}}", str(path)], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(out), header=None, names=keep)


def pair_table(n_genes):
    pairs = list(itertools.combinations(range(n_genes), 2))
    return pairs, pd.DataFrame({"gene_1": [f"gene_{a + 1}" for a, _ in pairs], "gene_2": [f"gene_{b + 1}" for _, b in pairs]})


def score_run(job):
    net, rep, path, n_genes, files = job
    pairs, table = pair_table(n_genes)
    d = read_mrna(path, n_genes, (T1, T2))
    order = np.random.default_rng(SEED).permutation(d.clone_id.unique())[:N_CLONES]          # clone ids in order of appearance, as in the BEELINE input builder
    quarter = N_CLONES // 4
    twin_b, cross_ids = order[quarter:2 * quarter], order[2 * quarter:]
    d = d.sort_values(["time_step", "clone_id", "replicate"])
    at = {(t, r): d[(d.time_step == t) & (d.replicate == r)].set_index("clone_id").sort_index() for t in (T1, T2) for r in (1, 2)}
    cols = [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    X = np.stack([at[(T2, r)][cols].to_numpy(float) for r in (1, 2)], axis=1)        # clones x sister x genes at 20 h
    same = table.copy()
    # stats = [twin_stats(X[:, :, a], X[:, :, b]) if X[:, :, a].std() and X[:, :, b].std() else dict(z_rho=np.nan, z_rho_Delta=np.nan) for a, b in pairs]   # [2026-11-18 replaced: variance]
    # stats = [twin_stats(X[:, :, a], X[:, :, b], variance=VARIANCE, warn=False) if X[:, :, a].std() and X[:, :, b].std() else dict(z_rho=np.nan, z_rho_Delta=np.nan, low_expression=True) for a, b in pairs]      [2026-12-03 replaced: low_expression was a sandwich key]
    stats = [twin_stats(X[:, :, a], X[:, :, b], variance=VARIANCE, warn=False) if X[:, :, a].std() and X[:, :, b].std() else dict(z_rho=np.nan, z_rho_Delta=np.nan) for a, b in pairs]
    same["z_rho_Delta"], same["z_rho"] = [s["z_rho_Delta"] for s in stats], [s["z_rho"] for s in stats]
    # if VARIANCE == "sandwich":      [2026-12-03 removed: sandwich variance]
        # same["low_expression"] = [s.get("low_expression", True) for s in stats]
    with np.errstate(all="ignore"):                                                  # directed score on the BEELINE-matched split
        R1 = np.column_stack([rankdata(at[(T1, 1)].loc[cross_ids][c]) for c in cols])
        R2 = np.column_stack([rankdata(at[(T2, 2)].loc[cross_ids][c]) for c in cols])
        R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
        C12 = R1.T @ R2 / len(cross_ids)
    Y = np.stack([at[(T2, r)].loc[twin_b][cols].to_numpy(float) for r in (1, 2)], axis=1)      # twin pairs at 20 h (rho_s)
    # st = [twin_stats(Y[:, :, a], Y[:, :, b]) if Y[:, :, a].std() and Y[:, :, b].std() else dict(C=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]   # [2026-11-18 replaced: variance]
    # st = [twin_stats(Y[:, :, a], Y[:, :, b], variance=VARIANCE, warn=False) if Y[:, :, a].std() and Y[:, :, b].std() else dict(C=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]   # [2026-11-18 renamed: C -> rho_s]
    st = [twin_stats(Y[:, :, a], Y[:, :, b], variance=VARIANCE, warn=False) if Y[:, :, a].std() and Y[:, :, b].std() else dict(rho_s=np.nan, S=np.nan, z_rho_s=np.nan) for a, b in pairs]
    split = table.copy()
    split["rho_cross_12"], split["rho_cross_21"] = [C12[a, b] for a, b in pairs], [C12[b, a] for a, b in pairs]
    # split["C"], split["S"], split["z_rho_s"] = [q["C"] for q in st], [q["S"] for q in st], [q["z_rho_s"] for q in st]   # [2026-11-18 renamed: C -> rho_s]
    split["rho_s"], split["S"], split["z_rho_s"] = [q["rho_s"] for q in st], [q["S"] for q in st], [q["z_rho_s"] for q in st]
    # if VARIANCE == "sandwich":                                                       # [2026-11-18] sandwich direction test z_dir      [2026-12-03 removed: sandwich variance]
        # with np.errstate(all="ignore"):
            # # for k, v in direction_test(R1, R2, st, pairs).items():   # [2026-11-19 replaced: package SD for low-expressed genes]
            # low_gene = ((expressed_fraction(at[(T1, 1)].loc[cross_ids][cols].to_numpy(float)) < MIN_EXPRESSED_FRACTION)
                        # | (expressed_fraction(at[(T2, 2)].loc[cross_ids][cols].to_numpy(float)) < MIN_EXPRESSED_FRACTION))
            # for k, v in direction_test(R1, R2, st, pairs, low_gene).items():
                # split[k] = v
    if VARIANCE == "exact":                                         # [2026-11-22] exact direction test (package z_dir)
        with np.errstate(all="ignore"):
            for k, v in direction_test_exact(R1, R2, st, pairs, cross_ids, twin_b).items():
                split[k] = v
    for design, frame in (("same_time", same), ("cross_12000", split)):
        files[design].parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(files[design], index=False)
    return net, rep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--networks", nargs="+", default=NETWORKS, choices=NETWORKS)
    parser.add_argument("--reps", nargs="+", type=int, default=list(range(10)))
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--output", default=str(FIGURE / "analysis_data" / "twinfer_scores"))
    parser.add_argument("--jobs", type=int, default=4)
    # parser.add_argument("--variance", default="sandwich", choices=["sandwich", "package"], help="[2026-11-18] standard deviations of the z-scores (twinfer variance option)")   # [2026-11-22 replaced: variance default sandwich -> exact (package change of 2026-11-22)]
    # parser.add_argument("--variance", default="exact", choices=["exact", "sandwich", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = new package default)")      [2026-12-03 replaced: sandwich removed]
    parser.add_argument("--variance", default="exact", choices=["exact", "package"], help="[2026-11-22] standard deviations of the z-scores (twinfer variance option; exact = package default)")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    global VARIANCE
    VARIANCE = args.variance
    jobs = []
    for net in args.networks:
        n_genes = len(pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t"))
        for rep in args.reps:
            files = {d: Path(args.output) / d / net / f"{net}_rep{rep}.csv" for d in ("same_time", "cross_12000")}
            if not all(f.exists() for f in files.values()):
                jobs.append((net, rep, Path(args.simulation_folder) / net / f"{net}_rep{rep}_div{DIVISION.get(net, 200)}_twins.csv", n_genes, files))
    print(f"{len(jobs)} runs to score")
    if args.dry_run:
        return
    with mp.Pool(args.jobs) as pool:
        for net, rep in pool.imap_unordered(score_run, jobs):
            print("done", net, rep, flush=True)


if __name__ == "__main__":
    main()
