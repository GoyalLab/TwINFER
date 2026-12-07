"""Pair statistics on the 20 h cells of the TWO-TIME-POINT split (the clone split behind the directed scores): Spearman correlation and the TwINFER scenario of every gene pair, synthetic and real networks.
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.
The split is the one of run_twinfer.py (synthetic: RandomState(101010) + twinfer _split_clones (1,1,2) of the sorted clone ids, sister at 1 h of every cross clone drawn with rng.randint(1, 3); real: default_rng(101010) permutation of the clone ids,
first 12,000 clones, N/4 twins at 1 h | N/4 twins at 20 h | N/2 cross clones, cross clone = sister 1 at 1 h and sister 2 at 20 h).
  Spearman  rho and two-sided t-test p of the two genes over ONE cell per clone among the cells of the split at 20 h (sister 1 of every twin clone at 20 h + the 20 h sister of every cross clone: independent cells)
  scenario  twin_stats on the twin pairs at 20 h of the split (3,000 real / 1,500 synthetic pairs): z_rho, z_rho_s, z_rho_Delta -> twinfer classify_inference_scenario (1 nothing, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity)
Inputs  : synthetic <project>/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/<set>/df_*.csv and final_figure_data/benchmarks/synthetic_network/simulation_data/cyclic_g<n>/ (as synthetic run_twinfer.py); real <project>/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/<net>/<net>_rep<k>_div<T>_twins.csv
Outputs : <analysis_data>/two_time_pair_stats/<set>/<network>_rep<k>.csv  (synthetic)  and  <analysis_data>/two_time_pair_stats/<net>_rep<k>.csv (real):  gene_1, gene_2, spearman_rho, spearman_p, z_rho, z_rho_s, z_rho_Delta, scenario
Usage   : source env.sh; python compute_two_time_pair_stats.py [--set synthetic|real|both] [--jobs 6] [--limit N]    (resumable: finished runs are skipped)
Runtime : about 10 s per synthetic run and up to a minute per real run (reading the simulation file)
"""
import argparse
import importlib.util
import itertools
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from twinfer.inference.covariance_decomposition_z_scores import _split_clones, classify_inference_scenario, twin_stats
# VARIANCE = "sandwich"   # [2026-11-18] variance of the z-scores (twinfer option; "package" = the earlier formulas; change here)   # [2026-11-22 replaced: variance default sandwich -> exact; p of z_rho_Delta (n_eff rule) in the classification]
VARIANCE = "exact"      # [2026-11-22] variance of the z-scores (twinfer option: exact / package; [2026-12-03] sandwich removed; change here)
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
# BENCH = Path(__file__).resolve().parent      [2026-12-06 replaced: moved into analysis_code / plot_code]
BENCH = Path(__file__).resolve().parent.parent
FIGURE = ROOT / "final_figure_data" / "benchmarks"
T1, T2 = 1, 20


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SYN = load(BENCH / "synthetic_network" / "analysis_code" / "run_twinfer.py", "syn_run_twinfer")
REAL = load(BENCH / "real_network" / "analysis_code" / "run_twinfer.py", "real_run_twinfer")


def spearman_table(cells, n_genes):
    """cells: cells x genes at 20 h, one per clone."""
    with np.errstate(all="ignore"):
        r = np.corrcoef(np.apply_along_axis(rankdata, 0, cells), rowvar=False)
        n = len(cells)
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
        p = 2 * stats.t.sf(np.abs(t), n - 2)
    return r, p


def pair_stats(twins, cells, genes):
    """twins: clones x sister x genes at 20 h; cells: independent cells x genes at 20 h."""
    pairs = list(itertools.combinations(range(len(genes)), 2))
    r, p = spearman_table(cells, len(genes))
    # st = [twin_stats(twins[:, :, a], twins[:, :, b]) if ...]   # [2026-11-18 replaced: variance]
    st = [twin_stats(twins[:, :, a], twins[:, :, b], variance=VARIANCE, warn=False) if twins[:, :, a].std() and twins[:, :, b].std() else dict(z_rho=np.nan, z_rho_s=np.nan, z_rho_Delta=np.nan) for a, b in pairs]
    # out = pd.DataFrame({"gene_1": [f"gene_{a + 1}" for a, _ in pairs], "gene_2": [f"gene_{b + 1}" for _, b in pairs], "spearman_rho": [r[a, b] for a, b in pairs], "spearman_p": [p[a, b] for a, b in pairs],   # [2026-11-22 replaced: variance default sandwich -> exact; p of z_rho_Delta (n_eff rule) in the classification]
    out = pd.DataFrame({"gene_1": [f"gene_{a + 1}" for a, _ in pairs], "gene_2": [f"gene_{b + 1}" for _, b in pairs], "spearman_rho": [r[a, b] for a, b in pairs], "spearman_p": [p[a, b] for a, b in pairs],
                        "p_rho_Delta": [s.get("p_rho_Delta", np.nan) for s in st], "n_eff": [s.get("n_eff", np.nan) for s in st],
                        "z_rho": [s["z_rho"] for s in st], "z_rho_s": [s["z_rho_s"] for s in st], "z_rho_Delta": [s["z_rho_Delta"] for s in st]})
    # out["scenario"] = classify_inference_scenario(out.z_rho, out.z_rho_s, out.z_rho_Delta)   # [2026-11-22 replaced: variance default sandwich -> exact; p of z_rho_Delta (n_eff rule) in the classification]
    out["scenario"] = classify_inference_scenario(out.z_rho, out.z_rho_s, out.z_rho_Delta, p_rho_Delta=out.p_rho_Delta if VARIANCE == "exact" else None)
    return out


def synthetic_job(job):
    network, rep, path, n_genes, out_file = job
    genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
    table = pd.read_csv(path, usecols=["time_step", "replicate", "clone_id"] + genes)
    rng = np.random.RandomState(101010)
    twin_a, twin_b, cross = _split_clones(sorted(table.clone_id.unique()), (1, 1, 2), rng)
    sister_a = rng.randint(1, 3, len(cross))
    key = table.set_index(["clone_id", "replicate", "time_step"]).sort_index()
    twins = np.stack([key.loc[[(c, r, T2) for c in twin_b]][genes].to_numpy(float) for r in (1, 2)], axis=1)
    cross_cells = key.loc[[(c, 3 - s, T2) for c, s in zip(cross, sister_a)]][genes].to_numpy(float)
    out = pair_stats(twins, np.vstack([twins[:, 0, :], cross_cells]), genes)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_file, index=False)
    return network, rep


def real_job(job):
    net, rep, path, n_genes, out_file = job
    both = REAL.read_mrna(path, n_genes, (T1, T2))                                   # clone ids in order of appearance of the 1 h / 20 h rows, as in run_twinfer.py
    order = np.random.default_rng(REAL.SEED).permutation(both.clone_id.unique())[:REAL.N_CLONES]
    d = both[both.time_step == T2]
    quarter = REAL.N_CLONES // 4
    twin_b, cross_ids = order[quarter:2 * quarter], order[2 * quarter:]
    cols = [f"gene_{g + 1}_mRNA" for g in range(n_genes)]
    at = {r: d[d.replicate == r].set_index("clone_id").sort_index() for r in (1, 2)}
    twins = np.stack([at[r].loc[twin_b][cols].to_numpy(float) for r in (1, 2)], axis=1)
    cross_cells = at[2].loc[cross_ids][cols].to_numpy(float)
    out = pair_stats(twins, np.vstack([twins[:, 0, :], cross_cells]), cols)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_file, index=False)
    return net, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    syn_jobs, real_jobs = [], []
    if args.set in ("synthetic", "both"):
        fig = FIGURE / "synthetic_network"
        for name in SYN.SETS:
            # files = SYN.cycle_files(ROOT / "simulation_data" / "synthetic_network", fig / "input_folder" / name) if name == "cycle_networks" \   # [2026-11-17 replaced: final simulation folder, no links] (line 106 of the statement below)
            # else SYN.simulation_files(ROOT / "simulation_data" / "network_configurations_6k_clones" / name, fig / "input_folder" / name)   # [2026-11-17 replaced: final simulation folder, no links] (line 107 of the statement below)
            files = SYN.cycle_files(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data", fig / "input_folder" / name) if name == "cycle_networks" \
                else SYN.simulation_files(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data" / "network_configurations_6k_clones" / name, fig / "input_folder" / name)
            for network, rep, path, n_genes in files:
                out = fig / "analysis_data" / "two_time_pair_stats" / name / f"{network}_rep{rep}.csv"
                if not out.exists():
                    syn_jobs.append((network, rep, path, n_genes, out))
    if args.set in ("real", "both"):
        fig = FIGURE / "real_network"
        # sim = ROOT / "simulation_data" / "real_networks_rule_model_12k"   # [2026-11-17 replaced: final simulation folder, no links]
        sim = ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"
        for net in REAL.NETWORKS:
            n_genes = len(pd.read_csv(sim / net / "gene_order.txt", sep="\t"))
            for rep in range(10):
                out = fig / "analysis_data" / "two_time_pair_stats" / net / f"{net}_rep{rep}.csv"
                if not out.exists():
                    real_jobs.append((net, rep, sim / net / f"{net}_rep{rep}_div{REAL.DIVISION.get(net, 200)}_twins.csv", n_genes, out))
    syn_jobs, real_jobs = syn_jobs[:args.limit], real_jobs[:args.limit]
    print(len(syn_jobs), "synthetic and", len(real_jobs), "real runs to compute", flush=True)
    with mp.Pool(args.jobs) as pool:
        for r in pool.imap_unordered(synthetic_job, syn_jobs):
            print("done", *r, flush=True)
        for r in pool.imap_unordered(real_job, real_jobs):
            print("done", *r, flush=True)


if __name__ == "__main__":
    main()
