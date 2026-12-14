"""Run the BEELINE methods (PIDC, PPCOR, SCODE, SCSGL, PEARSON, GRNBoost2, GENIE3) on the benchmark inputs, with the copy of BEELINE in beeline_core/.

New script. Why: the BEELINE inputs used to live in the BEELINE checkout (code/Beeline/inputs) and the runs were driven by configs and
launchers there; the inputs now sit next to the simulations (final_figure_data/benchmarks/*/simulation_data/beeline_input) and this script runs
the methods from the repository: beeline_core/ = BLRunner.py, the seven runners and the method scripts of the original BEELINE checkout
(unchanged, except that the paths of the installed software come from the settings file: beeline_core/BLRun/settings.py).
How   : one SLURM array task = one (run, group) pair of the settings (groups: main = PIDC PPCOR SCODE SCSGL PEARSON, grnboost2, genie3).
        The run is split into one piece per (network, replicate): a BEELINE yaml listing that one run folder is written to
        <config_dir>/<run>/<group>/<network>_simrep<k>.yaml, and `workers` BLRunner processes work through the pieces at the same time.
        Different pieces write to different folders, so they cannot collide. BLRunner --skip-populated: a method whose rankedEdges.csv exists
        is skipped, so a task that was stopped resumes where it was.
Input : <input_dir>/<network>/GroundTruthNetwork.csv, <input_dir>/<network>/simrep<k>/{ExpressionData.csv, PseudoTime.csv}
Output: <output_dir>/<network>/simrep<k>/<METHOD>/rankedEdges.csv (BEELINE layout; read by compute_metrics.py of each benchmark)
        logs: <config_dir>/<run>/<group>/logs/<network>_simrep<k>.{out,err}
Usage : python run_beeline.py [settings.json] list            (tasks and their number of pieces; nothing is run)
        python run_beeline.py [settings.json] <task> [--dry_run]
        sbatch --array=0-<n_tasks - 1> run_beeline.sbatch     (settings file named in run_beeline.sbatch)
Requires: the python of the BEELINE env (pyyaml), BEELINE's software as named in the "environment" block of the settings.
"""
# %% Imports
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

# %% Settings
HERE = Path(__file__).resolve().parent
CORE = HERE / "beeline_core"


# %% Functions
def read_settings(path):
    """Read the settings json and stop with a message if a required key (environment, algorithms, groups, runs, only, config_dir) is missing."""
    with open(path) as handle:
        settings = json.load(handle)
    missing = [k for k in ("environment", "algorithms", "groups", "runs", "only", "config_dir") if k not in settings]
    if missing:
        sys.exit(f"{path}: missing settings {missing}")
    return settings


def tasks(settings):
    """[(run, group)] in the order of the array tasks: runs (settings order, restricted by only.runs) x groups."""
    only = settings["only"]["runs"]
    return [(run, group) for run in settings["runs"] if not only or run in only for group in settings["groups"]]


def pieces(settings, run):
    """[(network, replicate folder)] of a run, restricted by only.networks / only.replicates."""
    input_dir = Path(settings["runs"][run]["input_dir"])
    networks, reps = settings["only"]["networks"], [f"simrep{k}" for k in settings["only"]["replicates"]]
    out = []
    for net in sorted(p for p in input_dir.iterdir() if (p / "GroundTruthNetwork.csv").exists()):
        if networks and net.name not in networks:
            continue
        for rep in sorted((d for d in net.iterdir() if d.is_dir() and (d / "ExpressionData.csv").exists()), key=lambda d: int(d.name[6:])):
            if not reps or rep.name in reps:
                out.append((net.name, rep.name))
    return out


def algorithms(settings, group):
    """Algorithm list of the settings with ``should_run`` set to True only for the methods of the group."""
    methods = settings["groups"][group]["methods"]
    out = []
    for a in settings["algorithms"]:
        a = json.loads(json.dumps(a))
        a["should_run"] = [a["algorithm_id"] in methods]
        out.append(a)
    return out


def write_piece_configs(settings, run, group):
    """One BEELINE yaml per (network, replicate); returns their paths."""
    folder = Path(settings["config_dir"]) / run / group
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    paths = []
    for net, rep in pieces(settings, run):
        config = {"input_settings": {"input_dir": settings["runs"][run]["input_dir"], "algorithms": algorithms(settings, group),
                                     "datasets": [{"dataset_id": net, "should_run": [True], "groundTruthNetwork": "GroundTruthNetwork.csv",
                                                   "runs": [{"run_id": rep}]}]},
                  "output_settings": {"output_dir": settings["runs"][run]["output_dir"], "experiment_id": ""}}
        path = folder / f"{net}_{rep}.yaml"
        with open(path, "w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        paths.append(path)
    return paths


def run_piece(config, python, env):
    """Run BLRunner.py for one config file in the BEELINE core folder, logging to ``logs/<config>.out/.err``; returns (config name, exit code)."""
    log = config.parent / "logs" / config.stem
    with open(f"{log}.out", "w") as out, open(f"{log}.err", "w") as err:
        code = subprocess.run([python, "BLRunner.py", "--config", str(config), "--yes", "--skip-populated"], cwd=CORE, env=env, stdout=out, stderr=err).returncode
    return config.stem, code


def main():
    """Command line entry point of the script: run the BEELINE methods (PIDC, PPCOR, SCODE, SCSGL, PEARSON, GRNBoost2, GENIE3) on the benchmark inputs, with the copy of BEELINE in beeline_core/."""
    args = sys.argv[1:]
    settings_file = next((a for a in args if a.endswith(".json")), str(HERE / "beeline_settings.json"))
    settings_file = str(Path(settings_file).resolve())
    settings = read_settings(settings_file)
    rest = [a for a in args if not a.endswith(".json") and not a.startswith("--")]
    all_tasks = tasks(settings)
    if not rest or rest[0] == "list":
        print(f"{len(all_tasks)} tasks ({settings_file}); sbatch --array=0-{len(all_tasks) - 1}")
        for i, (run, group) in enumerate(all_tasks):
            print(f"{i}\t{run}\t{group}\t{len(pieces(settings, run))} pieces\t{settings['runs'][run]['output_dir']}")
        return
    task = int(rest[0])
    run, group = all_tasks[task]
    configs = write_piece_configs(settings, run, group)
    workers = settings["groups"][group]["workers"] or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    env = dict(os.environ, BEELINE_SETTINGS=settings_file)                      # read by beeline_core/BLRun/settings.py
    print(f"task {task}: run {run}, group {group} ({', '.join(settings['groups'][group]['methods'])}), {len(configs)} pieces, {workers} workers", flush=True)
    if "--dry_run" in args:
        for c in configs[:5]:
            print("dry run:", settings["environment"]["beeline_python"], "BLRunner.py --config", c, "--yes --skip-populated")
        return
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, code in pool.map(lambda c: run_piece(c, settings["environment"]["beeline_python"], env), configs):
            print(f"{name}: {'ok' if code == 0 else f'FAILED (exit {code})'}", flush=True)
            if code:
                failed.append(name)
    print(f"task {task}: {len(configs) - len(failed)} pieces ok, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(1)


# %% Main
if __name__ == "__main__":
    main()
