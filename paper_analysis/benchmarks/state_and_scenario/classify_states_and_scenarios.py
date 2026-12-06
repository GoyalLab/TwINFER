"""Gene states (bimodal / shoulder / unimodal) and TwINFER inference scenarios of every gene pair, for the synthetic and the real benchmark networks.
[2026-11-22] --variance exact (new default; package change of 2026-11-22): package SDs for z_rho and z_rho_s, the exact within-clone SD for
           z_rho_Delta (normal p if n_eff >= 20, else exact shuffle p), the exact re-pairing SD for rho_dag, z_dir with the jackknife covariance;
           twin-clone cells only (cross sisters / singletons excluded unless --include-singletons where available). The tables of 2026-11-19
           (sandwich variance, singletons included) are archived in _archive/*before_exact_rerun_2026-11-22/; [2026-12-03] --variance sandwich removed.

Design: 6,000 clones = 12,000 cells at 20 h after the division (synthetic: the 6k-clone simulations; real: the first 6,000 clones of the seed-101010 permutation of the rule-model
simulations, division at 200 h, EMT 600 h). Cells are the same as in run_twinfer.py (t20_all / same_time).
Gene state   from the protein of the gene in these cells, see states_common.py (dip test on log and raw protein; shoulder = 2-component separation D >= 2.4 on raw protein).
Pair state   multi_state            both genes bimodal                            (primary call: a state axis that moves only one gene cannot create a correlation)
             multi_state_either     at least one gene bimodal
             multi_state_incl_shoulder  both genes bimodal or shoulder (sensitivity)
Scenario     1 nothing, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity, from z_rho, z_rho_s, z_rho_Delta at 20 h with twinfer's classify_inference_scenario
             (thresholds 1.96, 2.326, 1.96, no multiple-testing correction). Synthetic: z-scores read from analysis_data/twinfer_scores/t20_all (run_twinfer.py);
             real: computed here from the mRNA with twin_stats (same cells).

Inputs  : simulation_data (see run_twinfer.py of each set), synthetic analysis_data/twinfer_scores/t20_all
Outputs : <analysis_data>/state_scenario[_t<time>]/<set>/genes/<network>_rep<k>.csv   one row per gene: dip_log, p_log, dip_raw, p_raw, D_raw, state
          <analysis_data>/state_scenario/<set>/pairs/<network>_rep<k>.csv   one row per gene pair: both gene states, multi-state flags, z_rho, z_rho_s, z_rho_Delta, scenario
          <plot_data>/synthetic_gene_states.csv, synthetic_pair_states.csv   (all runs; --combine) and the real_ versions
Usage   : source env.sh; python classify_states_and_scenarios.py --kind synthetic|real [--time 20] [--jobs 4] [--limit N] [--dry_run] [--combine]
          resumable: a run whose two output files exist is skipped
Requires: numpy, pandas, scipy, scikit-learn, diptest, twinfer
"""
import argparse
import importlib.util
import itertools
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from states_common import N_CLONES, classify_gene, read_protein
from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario, twin_stats_or_nan
# VARIANCE = "sandwich"   # [2026-11-18] variance of the z-scores (twinfer option; "package" = the earlier formulas; change here)   # [2026-11-22 replaced: variance default sandwich -> exact; p of z_rho_Delta (n_eff rule) in the classification]
VARIANCE = "exact"      # [2026-11-22] variance of the z-scores (twinfer option: exact / package; [2026-12-03] sandwich removed; change here)
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
BENCH = ROOT / "final_figure_data" / "benchmarks"
CODE = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jobs_synthetic(args):
    m = load(CODE / "synthetic_network" / "analysis_code" / "run_twinfer.py", "syn_run_twinfer")
    fig, sim = BENCH / "synthetic_network", ROOT / "simulation_data"
    # [2026-12-03] folders as arguments (12k-clone set, synthetic_network/analysis_code/run_analysis_12k_clones.py); defaults = the 6k-clone folders as before
    sim_root = Path(args.synthetic_simulation_folder) if getattr(args, "synthetic_simulation_folder", None) else fig / "simulation_data" / "network_configurations_6k_clones"
    cycle_root = Path(args.synthetic_cycle_folder) if getattr(args, "synthetic_cycle_folder", None) else fig / "simulation_data"
    analysis = Path(args.analysis_data) if getattr(args, "analysis_data", None) else fig / "analysis_data"
    out = []
    for s in ("six_gene_random_networks", "cycle_chain_autoreg_networks"):
        # for net, rep, path, n in m.simulation_files(fig / "simulation_data" / "network_configurations_6k_clones" / s, fig / "input_folder" / s):      [2026-12-03 replaced: sim_root / analysis]
        #     out.append((s, net, rep, path, n, fig / "analysis_data" / "twinfer_scores" / "t20_all" / s / f"{net}_rep{rep}.csv"))
        for net, rep, path, n in m.simulation_files(sim_root / s, fig / "input_folder" / s):
            out.append((s, net, rep, path, n, analysis / "twinfer_scores" / "t20_all" / s / f"{net}_rep{rep}.csv"))
    # for net, rep, path, n in m.cycle_files(fig / "simulation_data", fig / "input_folder" / "cycle_networks"):      [2026-12-03 replaced: cycle_root / analysis]
    #     out.append(("cycle_networks", net, rep, path, n, fig / "analysis_data" / "twinfer_scores" / "t20_all" / "cycle_networks" / f"{net}_rep{rep}.csv"))
    for net, rep, path, n in m.cycle_files(cycle_root, fig / "input_folder" / "cycle_networks"):
        out.append(("cycle_networks", net, rep, path, n, analysis / "twinfer_scores" / "t20_all" / "cycle_networks" / f"{net}_rep{rep}.csv"))
    return out


# [2026-11-17 removed: the 12,000-clone synthetic set is not used (only 6k clones in the benchmarks) and its simulations are deleted]
# def jobs_synthetic_12k():
#     m = load(CODE / "synthetic_network" / "analysis_code" / "run_twinfer.py", "syn_run_twinfer")
#     fig, s = BENCH / "synthetic_network", "six_gene_random_networks"
#     return [(s, net, rep, path, n, None) for net, rep, path, n in m.simulation_files(fig / "simulation_data" / "network_configurations_12k_clones" / s, fig / "input_folder" / s)]


def jobs_real(args):
    m = load(CODE / "real_network" / "analysis_code" / "run_twinfer.py", "real_run_twinfer")
    # folder = Path(getattr(args, "simulation_folder", None) or ROOT / "simulation_data" / "real_networks_rule_model_12k")   # [2026-11-17 replaced: final simulation folder, no links]
    folder = Path(getattr(args, "simulation_folder", None) or ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k")
    out = []
    for net in m.NETWORKS:
        n = len(pd.read_csv(folder / net / "gene_order.txt", sep="\t"))
        for rep in range(10):
            out.append(("real", net, rep, folder / net / f"{net}_rep{rep}_div{m.DIVISION.get(net, 200)}_twins.csv", n, None))
    return out


def run_one(job):
    kind, s, net, rep, path, n, z_file, out_dir, time, n_clones = job
    from_file = kind == "synthetic" and time == 20 and n_clones == 6000            # 20 h synthetic: z-scores of run_twinfer.py (t20_all); otherwise computed here with twin_stats
    d = read_protein(path, n, t=time, mrna=not from_file, n_clones=n_clones)
    if len(d) == 0:
        raise ValueError(f"no rows at time_step {time} in {path}")
    genes = [f"gene_{i + 1}" for i in range(n)]
    rows = []
    for i, g in enumerate(genes):
        rows.append(dict(set=s, network=net, rep=rep, gene=g, **classify_gene(d[f"{g}_protein"].to_numpy(float))))
    gene_table = pd.DataFrame(rows)
    state = dict(zip(gene_table.gene, gene_table.state))
    pairs = list(itertools.combinations(range(n), 2))
    if from_file:
        z = pd.read_csv(z_file)[["gene_1", "gene_2", "z_rho", "z_rho_s", "z_rho_Delta"]]
    else:
        d = d.sort_values(["clone_id", "replicate"])
        X = {g: d[f"{g}_mRNA"].to_numpy(float).reshape(-1, 2) for g in genes}     # clones x sisters (both sisters present at 20 h)
        # st = [twin_stats_or_nan(X[genes[a]], X[genes[b]]) for a, b in pairs]   # [2026-11-18 replaced: variance]
        st = [twin_stats_or_nan(X[genes[a]], X[genes[b]], VARIANCE, warn=False) for a, b in pairs]
        # z = pd.DataFrame({"gene_1": [genes[a] for a, _ in pairs], "gene_2": [genes[b] for _, b in pairs], "z_rho": [q["z_rho"] for q in st], "z_rho_s": [q["z_rho_s"] for q in st], "z_rho_Delta": [q["z_rho_Delta"] for q in st]})   # [2026-11-22 replaced: variance default sandwich -> exact; p of z_rho_Delta (n_eff rule) in the classification]
        z = pd.DataFrame({"gene_1": [genes[a] for a, _ in pairs], "gene_2": [genes[b] for _, b in pairs], "z_rho": [q["z_rho"] for q in st], "z_rho_s": [q["z_rho_s"] for q in st], "z_rho_Delta": [q["z_rho_Delta"] for q in st],
                          "p_rho_Delta": [q.get("p_rho_Delta", np.nan) for q in st], "n_eff": [q.get("n_eff", np.nan) for q in st]})
    z.insert(0, "rep", rep); z.insert(0, "network", net); z.insert(0, "set", s)
    z["state_1"], z["state_2"] = z.gene_1.map(state), z.gene_2.map(state)
    b1, b2 = z.state_1 == "bimodal", z.state_2 == "bimodal"
    nb1, nb2 = z.state_1 != "unimodal", z.state_2 != "unimodal"
    z["multi_state"], z["multi_state_either"], z["multi_state_incl_shoulder"] = b1 & b2, b1 | b2, nb1 & nb2
    # z["scenario"] = classify_inference_scenario(z.z_rho, z.z_rho_s, z.z_rho_Delta)   # [2026-11-22 replaced: variance default sandwich -> exact; p of z_rho_Delta (n_eff rule) in the classification]
    z["scenario"] = classify_inference_scenario(z.z_rho, z.z_rho_s, z.z_rho_Delta, p_rho_Delta=z.p_rho_Delta if (VARIANCE == "exact" and "p_rho_Delta" in z) else None)
    for sub, table in (("genes", gene_table), ("pairs", z)):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / sub / f"{net}_rep{rep}.csv", index=False)
    return net, rep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["synthetic", "real"], required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--time", type=int, default=20, help="time_step (hours after the division) to read; 20 = the default analysis, others write to state_scenario_t<time>")
    # parser.add_argument("--n_clones", type=int, default=6000, help="clones used (real: first n of the permutation; synthetic 12000: the 12k-clone simulations, six_gene_random_networks only); other values write to state_scenario_n<n>")   # [2026-11-17 replaced]
    parser.add_argument("--n_clones", type=int, default=6000, help="clones used (real: first n of the permutation; synthetic: 6000 only); other values write to state_scenario_n<n>")
    parser.add_argument("--simulation_folder", default=None, help="real networks: folder of the rule-model simulations (default real_networks_rule_model_12k)")
    parser.add_argument("--label", default="", help="appended to the output names (state_scenario_<label>, ..._<label>.csv), e.g. or")
    parser.add_argument("--networks", nargs="+", default=None, help="only these networks")
    parser.add_argument("--combine", action="store_true", help="only concatenate the per-run files into plot_data")
    # [2026-12-03 added] synthetic only, other folders (12k-clone set); defaults = the final 6k-clone folders
    parser.add_argument("--synthetic_simulation_folder", default=None, help="folder with <set>/df_*.csv (default simulation_data/network_configurations_6k_clones)")
    parser.add_argument("--synthetic_cycle_folder", default=None, help="folder with cyclic_g<n>/ (default simulation_data)")
    parser.add_argument("--analysis_data", default=None, help="default <final_figure_data>/benchmarks/<kind>_network/analysis_data (twinfer_scores in, state_scenario out)")
    parser.add_argument("--plot_data", default=None, help="default <final_figure_data>/benchmarks/<kind>_network/plot_data (--combine output)")
    args = parser.parse_args()
    base = BENCH / f"{args.kind}_network"
    analysis_dir = Path(args.analysis_data) if args.analysis_data else base / "analysis_data"      # [2026-12-03]
    plot_dir = Path(args.plot_data) if args.plot_data else base / "plot_data"
    tag = ("" if args.time == 20 else f"_t{args.time}") + ("" if args.n_clones == 6000 else f"_n{args.n_clones}") + (f"_{args.label}" if args.label else "")
    runs = (jobs_synthetic if args.kind == "synthetic" else jobs_real)(args)
    # if args.kind == "synthetic" and args.n_clones == 12000:   # [2026-11-17 removed: 12k synthetic set not used]
    #     runs = jobs_synthetic_12k()
    assert not (args.kind == "synthetic" and args.n_clones != 6000), "synthetic networks: only the 6000-clone simulations exist (--n_clones 6000)"
    if args.combine:
        for sub in ("genes", "pairs"):
            # files = sorted((base / "analysis_data" / f"state_scenario{tag}").glob(f"*/{sub}/*.csv"))      [2026-12-03 replaced: analysis_dir / plot_dir]
            # pd.concat([pd.read_csv(f) for f in files]).to_csv(base / "plot_data" / f"{args.kind}_{sub[:-1]}_states{tag}.csv", index=False)
            files = sorted((analysis_dir / f"state_scenario{tag}").glob(f"*/{sub}/*.csv"))
            pd.concat([pd.read_csv(f) for f in files]).to_csv(plot_dir / f"{args.kind}_{sub[:-1]}_states{tag}.csv", index=False)
            print(sub, len(files), "files combined")
        return
    jobs = []
    for s, net, rep, path, n, z_file in runs:
        if args.networks and net not in args.networks:
            continue
        # out_dir = base / "analysis_data" / f"state_scenario{tag}" / s      [2026-12-03 replaced: analysis_dir]
        out_dir = analysis_dir / f"state_scenario{tag}" / s
        if not ((out_dir / "genes" / f"{net}_rep{rep}.csv").exists() and (out_dir / "pairs" / f"{net}_rep{rep}.csv").exists()):
            jobs.append((args.kind, s, net, rep, path, n, z_file, out_dir, args.time, args.n_clones))
    jobs = jobs[: args.limit]
    print(f"{len(jobs)} runs to classify")
    if args.dry_run:
        return
    with mp.Pool(args.jobs) as pool:
        for net, rep in pool.imap_unordered(run_one, jobs):
            print("done", net, rep, flush=True)


if __name__ == "__main__":
    main()
