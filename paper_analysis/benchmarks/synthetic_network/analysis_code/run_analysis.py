"""Run one step of the synthetic-network analysis, with the folders in analysis_settings.json.

  check              every network has one simulation file of 12,000 clones per replicate
  twinfer            TwINFER scores (run_twinfer.py)
  beeline_inputs     inputs of the other methods (build_beeline_inputs.py)
  spearman           co-expression baseline (../../analysis_code/compute_spearman_baseline.py)
  prepare            the four steps above
  metrics            AUPRC and top-k F1, undirected and directed (compute_metrics.py)
  metrics_extra      signed metrics (compute_metrics_signed.py) and undirected metrics on 1 h and 20 h
                     (../../analysis_code/compute_metrics_undirected_two_time.py)
  nonedge            correlated pairs without an edge (../../analysis_code/pair_scenarios.py and nonedge_correlated_pairs.py)
  inferred_network   one network with its inferred edges (../plot_code/plot_inferred_network.py)
Run the other methods with ../../beeline/run_other_methods.py after prepare and before metrics. Existing scores and inputs are kept.

Input     analysis_settings.json    (or another settings file, given before the step)
Output    scores in <analysis_data>, tables in <plot_data>, figures in <final_plots>
Example   python3 run_analysis.py prepare
          sbatch run_analysis.sbatch prepare
"""
# %% Imports
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

# %% Settings
HERE = Path(__file__).resolve().parent
STEPS = ("check", "twinfer", "beeline_inputs", "spearman", "prepare", "metrics", "metrics_extra", "nonedge", "inferred_network")
FILE = re.compile(r"^df_(grn_.+?_network\d+)_replicate(\d+)_\d{8}_\d{6}_ncells_(\d+)_\1_replicate\2_[0-9a-fA-F]+\.csv$")
CYCLE = re.compile(r"^df_cyclic_g(\d)_replicate_(\d+)_\d{8}_\d{6}_ncells_(\d+)_cyclic_g\1_replicate_\2_[0-9a-fA-F]+\.csv$")


# %% Functions
def check(s):
    """Stop unless every network has exactly one file of 12,000 clones per expected replicate."""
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
    """Print the command and run it (stop on failure) in this folder with the environment ``env``."""
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(c) for c in command], check=True, env=env, cwd=HERE)


def main():
    """Command line entry point."""
    args = sys.argv[1:]
    settings_file = Path(args.pop(0)) if args and args[0].endswith(".json") else HERE / "analysis_settings.json"
    if len(args) != 1 or args[0] not in STEPS:
        sys.exit(f"usage: python3 run_analysis.py [settings.json] <{'|'.join(STEPS)}>")
    step = args[0]
    s = read_json_settings(settings_file)
    env = dict(os.environ, TWINFER_DATA_ROOT=s["twinfer_data_root"], OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    repo = HERE.parents[3]
    env["PYTHONPATH"] = os.pathsep.join([str(repo / "package"), str(repo)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    py, root, analysis = s["python"], s["simulation_root"], Path(s["analysis_data"])
    paths = ["--simulation_folder", root, "--cycle_simulation_folder", root, "--input_folder", s["input_folder"]]
    if step in ("check", "prepare"):
        check(s)
    if step in ("twinfer", "prepare"):
        run([py, "run_twinfer.py", "--sets", *s["sets"], *paths, "--output", analysis / "twinfer_scores", "--jobs", s["jobs"]], env)
    if step in ("beeline_inputs", "prepare"):
        commands = [[py, "build_beeline_inputs.py", "--schemes", scheme, "--sets", name, *paths, "--input_root", s["beeline_input"]]
                    for scheme in ("t20_all", "t1_t20") for name in s["sets"]]
        with ThreadPoolExecutor(min(len(commands), s["jobs"])) as pool:
            list(pool.map(lambda c: run(c, env), commands))
    if step in ("spearman", "prepare"):
        run(
            [
                py,
                HERE.parents[1] / "analysis_code" / "compute_spearman_baseline.py",
                "--set",
                "synthetic",
                "--synthetic_inputs",
                s["beeline_input"],
                "--synthetic_analysis_data",
                analysis,
            ],
            env,
        )
    if step == "metrics":
        common = ["--sets", *s["sets"], "--input_folder", s["input_folder"], "--analysis_data", analysis, "--plot_data", s["plot_data"]]
        run([py, "compute_metrics.py", *common], env)
        run([py, "compute_metrics.py", *common, "--directed_only", "--directed_beeline", analysis / "beeline_output" / "t1_t20"], env)
    if step == "metrics_extra":
        run([py, "compute_metrics_signed.py", "--input_folder", s["input_folder"], "--analysis_data", analysis, "--plot_data", s["plot_data"],
             "--directed_beeline", analysis / "beeline_output" / "t1_t20"], env)
        run(
            [
                py,
                HERE.parents[1] / "analysis_code" / "compute_metrics_undirected_two_time.py",
                "--set",
                "synthetic",
                "--synthetic_analysis_data",
                analysis,
                "--synthetic_plot_data",
                s["plot_data"],
            ],
            env,
        )
    if step == "nonedge":
        run([py, HERE.parents[1] / "analysis_code" / "pair_scenarios.py", "--set", "synthetic", "--output", s["plot_data"]], env)
        run(
            [
                py,
                HERE.parents[1] / "analysis_code" / "nonedge_correlated_pairs.py",
                "--set",
                "synthetic",
                "--one_per_clone",
                "--synthetic_inputs",
                s["beeline_input"],
                "--synthetic_analysis_data",
                analysis,
                "--synthetic_plot_data",
                s["plot_data"],
            ],
            env,
        )
    if step == "inferred_network":
        run(
            [
                py,
                HERE.parent / "plot_code" / "plot_inferred_network.py",
                "--grid",
                "--network",
                "grn_n10_e10_c5_a0_pos50_network1",
                "--set",
                "cycle_chain_autoreg_networks",
                "--natural_order",
                "--best_by",
                "topk_f1",
                "--edge_linewidth",
                "0.5",
                "--input_folder",
                s["input_folder"],
                "--analysis_data",
                analysis,
                "--beeline_folder",
                analysis / "beeline_output" / "t1_t20",
                "--plot_data",
                s["plot_data"],
                "--output",
                s["final_plots"],
            ],
            env,
        )
    print(f"step {step} finished")


# %% Main
if __name__ == "__main__":
    main()
