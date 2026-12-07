"""TwINFER scores, BEELINE inputs, SPEARMAN baseline and metrics of the 12,000-clone synthetic set, with the paths of analysis_settings_12k_clones.json.

[2026-12-02] New script. Why: the 12k set (replicates 0-4 new 12k simulations, 5-9 stacked 6k pairs) is analysed with the same scripts as the 6k set,
but every input and output folder differs; this driver reads them from one settings file and calls the existing scripts with them:
  check           every (set, network) has exactly one simulation file per expected replicate (stops on a missing or duplicate file)
  twinfer         run_twinfer.py           -> <analysis_data>/twinfer_scores/{t20_all,t1_t20,directed}/<set>/<network>_rep<k>.csv
  beeline_inputs  build_beeline_inputs.py, one process per (scheme, set) -> <beeline_input>/<scheme>/<set>/<network>/simrep<k>/
  spearman        ../../analysis_code/compute_spearman_baseline.py --set synthetic   -> <analysis_data>/beeline_output/<scheme>/<set>/<network>/simrep<k>/SPEARMAN/
  prepare         check + twinfer + beeline_inputs + spearman (the SLURM job before the BEELINE runs)
  metrics         compute_metrics.py (undirected, then --directed_only) -> <plot_data>/  (after the BEELINE runs: beeline/run_beeline_synthetic_12k_clones.sbatch)
  metrics_extra   [2026-12-03] compute_metrics_signed.py (replicates_signed.csv, summary_signed_by_type.csv: signed radars) and ../../analysis_code/compute_metrics_undirected_two_time.py --set synthetic
                  (replicates_[signed_]undirected_two_time.csv: mean-metric radars, variant two_time) -> <plot_data>/
  nonedge         [2026-12-03] input of ../../plot_code/plot_nonedge_and_direction_250pt_45deg.py (co-expressed non-edges, left panel): ../../state_and_scenario/classify_states_and_scenarios.py
                  (gene states + TwINFER scenario per pair, <analysis_data>/state_scenario/, then --combine -> synthetic_pair_states.csv), classify_pair_motifs.py (synthetic_pair_groups.csv),
                  ../../analysis_code/nonedge_correlated_pairs.py --one_per_clone (nonedge_correlated_allpairs_synthetic_oneclone.csv ...) -> <plot_data>/
  inferred_network [2026-12-03] final 2 x 2 inferred-network figure (ground truth | co-expression / TwINFER | best BEELINE, best top-k F1 replicate of each method)
                  of grn_n10_e10_c5_a0_pos50_rep1: ../plot_code/plot_inferred_network.py --grid (needs <plot_data>/replicates_directed.csv of the metrics step)
                  -> <plot_data>/synthetic_inferred_network_<network>_2x2.csv, <final_plots>/inferred_networks/directed/synthetic_inferred_network_<network>_2x2.pdf
All steps are resumable (existing outputs are skipped by the scripts they call).
Usage : python run_analysis_12k_clones.py [settings.json] <step>      (or sbatch run_analysis_12k_clones.sbatch <step>)
"""
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# STEPS = ("check", "twinfer", "beeline_inputs", "spearman", "prepare", "metrics")      [2026-12-03: + metrics_extra]
# STEPS = ("check", "twinfer", "beeline_inputs", "spearman", "prepare", "metrics", "metrics_extra")      [2026-12-03: + nonedge]
# STEPS = ("check", "twinfer", "beeline_inputs", "spearman", "prepare", "metrics", "metrics_extra", "nonedge")      [2026-12-03: + inferred_network]
STEPS = ("check", "twinfer", "beeline_inputs", "spearman", "prepare", "metrics", "metrics_extra", "nonedge", "inferred_network")
FILE = re.compile(r"^df_(grn_.+?_rep\d+)_rep(\d+)_\d{8}_\d{6}_ncells_(\d+)_\1_rep\2_[0-9a-fA-F]+\.csv$")     # as run_twinfer.py / run_beeline.py
CYCLE = re.compile(r"^df_cyclic_g(\d)_rep_(\d+)_\d{8}_\d{6}_ncells_(\d+)_cyclic_g\1_rep_\2_[0-9a-fA-F]+\.csv$")


def check(s):
    """One file per (set, network, replicate), all replicates present, 12,000 clones each; files not matching the patterns are reported."""
    root, problems, n = Path(s["simulation_root"]), [], 0
    for name in s["sets"]:
        folders = [root / f"cyclic_g{g}" for g in (3, 4, 5, 6)] if name == "cycle_networks" else [root / name]
        networks = [f"cycle_g{g}" for g in (3, 4, 5, 6)] if name == "cycle_networks" \
            else sorted(p.stem for p in (Path(s["input_folder"]) / name).glob("*.txt"))
        seen = Counter()
        for folder in folders:
            for path in sorted(folder.glob("df_*.csv")):
                m = (CYCLE if name == "cycle_networks" else FILE).match(path.name)
                if not m:
                    problems.append(f"unmatched file name: {path}")
                    continue
                net = f"cycle_g{m.group(1)}" if name == "cycle_networks" else m.group(1)
                seen[(net, int(m.group(2)))] += 1
                if int(m.group(3)) != 12000:
                    problems.append(f"not 12,000 clones: {path}")
        for net in networks:
            for k in s["expected_replicates"]:
                if seen[(net, k)] != 1:
                    problems.append(f"{name} {net} replicate {k}: {seen[(net, k)]} files")
        extra = [key for key in seen if key[0] not in networks or key[1] not in s["expected_replicates"]]
        problems += [f"{name} {key}: not expected" for key in extra]
        n += sum(seen.values())
        print(f"check {name}: {len(networks)} networks, {sum(seen.values())} files")
    for p in problems:
        print("PROBLEM", p)
    if problems:
        sys.exit(f"check failed: {len(problems)} problems")
    print(f"check passed: {n} simulation files")


def run(command, env):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(c) for c in command], check=True, env=env, cwd=HERE)


def main():
    args = sys.argv[1:]
    settings_file = Path(args.pop(0)) if args and args[0].endswith(".json") else HERE / "analysis_settings_12k_clones.json"
    if len(args) != 1 or args[0] not in STEPS:
        sys.exit(f"usage: python run_analysis_12k_clones.py [settings.json] <{'|'.join(STEPS)}>")
    step = args[0]
    s = json.load(open(settings_file))
    env = dict(os.environ, TWINFER_DATA_ROOT=s["twinfer_data_root"], OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    # [2026-12-03 added] as env.sh: repo root + package on the path (compute_metrics_signed.py / compute_metrics_undirected_two_time.py import paper_analysis.benchmarks.signed_scoring)
    repo = HERE.parents[3]
    env["PYTHONPATH"] = os.pathsep.join([str(repo / "package"), str(repo)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    py, root, analysis = s["python"], s["simulation_root"], Path(s["analysis_data"])
    paths = ["--simulation_folder", root, "--cycle_simulation_folder", root, "--input_folder", s["input_folder"]]
    if step in ("check", "prepare"):
        check(s)
    if step in ("twinfer", "prepare"):
        run([py, "run_twinfer.py", "--sets", *s["sets"], *paths, "--output", analysis / "twinfer_scores", "--jobs", s["jobs"]], env)
    if step in ("beeline_inputs", "prepare"):
        # commands = [[py, "run_beeline.py", "--prepare_only", "--schemes", scheme, "--sets", name, *paths, "--input_root", s["beeline_input"], "--output", analysis]   # [2026-12-06 replaced: build_beeline_inputs.py]
        commands = [[py, "build_beeline_inputs.py", "--schemes", scheme, "--sets", name, *paths, "--input_root", s["beeline_input"]]
                    for scheme in ("t20_all", "t1_t20") for name in s["sets"]]
        with ThreadPoolExecutor(min(len(commands), s["jobs"])) as pool:
            list(pool.map(lambda c: run(c, env), commands))
    if step in ("spearman", "prepare"):
        # run([py, HERE.parents[1] / "compute_spearman_baseline.py", "--set", "synthetic", "--synthetic_inputs", s["beeline_input"], "--synthetic_analysis_data", analysis], env)      [2026-12-06 replaced: moved into plot_code / analysis_code]
        run([py, HERE.parents[1] / "analysis_code" / "compute_spearman_baseline.py", "--set", "synthetic", "--synthetic_inputs", s["beeline_input"], "--synthetic_analysis_data", analysis], env)
    if step == "metrics":
        common = ["--sets", *s["sets"], "--input_folder", s["input_folder"], "--analysis_data", analysis, "--plot_data", s["plot_data"]]
        run([py, "compute_metrics.py", *common], env)
        run([py, "compute_metrics.py", *common, "--directed_only", "--directed_beeline", analysis / "beeline_output" / "t1_t20"], env)
    if step == "metrics_extra":                                          # [2026-12-03 added]
        run([py, "compute_metrics_signed.py", "--input_folder", s["input_folder"], "--analysis_data", analysis, "--plot_data", s["plot_data"],
             "--directed_beeline", analysis / "beeline_output" / "t1_t20"], env)
        # run([py, HERE.parents[1] / "compute_metrics_undirected_two_time.py", "--set", "synthetic", "--synthetic_analysis_data", analysis, "--synthetic_plot_data", s["plot_data"]], env)      [2026-12-06 replaced: moved into plot_code / analysis_code]
        run([py, HERE.parents[1] / "analysis_code" / "compute_metrics_undirected_two_time.py", "--set", "synthetic", "--synthetic_analysis_data", analysis, "--synthetic_plot_data", s["plot_data"]], env)
    if step == "nonedge":                                                # [2026-12-03 added]
        states = HERE.parents[1] / "state_and_scenario"
        folders = ["--synthetic_simulation_folder", root, "--synthetic_cycle_folder", root, "--analysis_data", analysis, "--plot_data", s["plot_data"]]
        run([py, states / "classify_states_and_scenarios.py", "--kind", "synthetic", "--jobs", s["jobs"], *folders], env)
        run([py, states / "classify_states_and_scenarios.py", "--kind", "synthetic", "--combine", *folders], env)
        run([py, states / "classify_pair_motifs.py", "--kind", "synthetic", "--plot_data", s["plot_data"]], env)
        # run([py, HERE.parents[1] / "nonedge_correlated_pairs.py", "--set", "synthetic", "--one_per_clone", "--synthetic_inputs", s["beeline_input"],      [2026-12-06 replaced: moved into plot_code / analysis_code]
        run([py, HERE.parents[1] / "analysis_code" / "nonedge_correlated_pairs.py", "--set", "synthetic", "--one_per_clone", "--synthetic_inputs", s["beeline_input"],
             "--synthetic_analysis_data", analysis, "--synthetic_plot_data", s["plot_data"]], env)
    if step == "inferred_network":                                       # [2026-12-03 added] same options as the 6k final figure of 2026-11-26
        run([py, HERE.parent / "plot_code" / "plot_inferred_network.py", "--grid", "--network", "grn_n10_e10_c5_a0_pos50_rep1", "--set", "cycle_chain_autoreg_networks",
             "--natural_order", "--best_by", "topk_f1", "--edge_linewidth", "0.25", "--input_folder", s["input_folder"], "--analysis_data", analysis,
             "--beeline_folder", analysis / "beeline_output" / "t1_t20", "--plot_data", s["plot_data"], "--output", s["final_plots"]], env)
    print(f"step {step} finished")


if __name__ == "__main__":
    main()
