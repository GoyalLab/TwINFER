"""Run the other network-inference methods on the benchmark data: PIDC, PPCOR, SCODE, SCSGL, GRNBoost2, GENIE3 and GENIE3 (jitter).

The methods run through beeline_core/, our adapted copy of BEELINE (see README.md). Co-expression is computed by ../analysis_code/compute_spearman_baseline.py.

One task is one run of the settings file (a network set at one or two time points) with one group of methods. Inside a task every network and
replicate is a separate BEELINE run, and several of them run at the same time. A method that already has a result is skipped, so a stopped task
can be submitted again.

Input
    <input_dir>/<network>/GroundTruthNetwork.csv and <input_dir>/<network>/replicate<k>/{ExpressionData.csv, PseudoTime.csv}
Output
    <output_dir>/<network>/replicate<k>/<METHOD>/rankedEdges.csv
    <config_dir>/<run>/<group>/logs/<network>_replicate<k>.{out,err}
Example
    python3 run_other_methods.py settings.json list          show the tasks
    python3 run_other_methods.py settings.json 3 --dry_run   show the first commands of task 3
    python3 run_other_methods.py settings.json 3             run task 3
Use the python named beeline_python in the settings file.
"""
# %% Imports
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

# %% Settings
HERE = Path(__file__).resolve().parent
CORE = HERE / "beeline_core"


# %% Functions
def read_settings(path):
    """Read the settings file and stop if a part is missing."""
    settings = read_json_settings(path)
    missing = [k for k in ("environment", "algorithms", "groups", "runs", "only", "config_dir") if k not in settings]
    if missing:
        sys.exit(f"{path}: missing settings {missing}")
    return settings


def tasks(settings):
    """All (run, group) pairs, in the order of the task numbers."""
    only = settings["only"]["runs"]
    return [(run, group) for run in settings["runs"] if not only or run in only for group in settings["groups"]]


def pieces(settings, run):
    """All (network, replicate folder) pairs of a run."""
    input_dir = Path(settings["runs"][run]["input_dir"])
    networks, replicates = settings["only"]["networks"], [f"replicate{k}" for k in settings["only"]["replicates"]]
    out = []
    for net in sorted(p for p in input_dir.iterdir() if (p / "GroundTruthNetwork.csv").exists()):
        if networks and net.name not in networks:
            continue
        for replicate in sorted((d for d in net.iterdir() if d.is_dir() and (d / "ExpressionData.csv").exists()), key=lambda d: int(d.name.removeprefix("replicate"))):
            if not replicates or replicate.name in replicates:
                out.append((net.name, replicate.name))
    return out


def algorithms(settings, group):
    """The methods of the settings file, switched on only if they belong to the group."""
    methods = settings["groups"][group]["methods"]
    out = []
    for a in settings["algorithms"]:
        a = json.loads(json.dumps(a))
        a["should_run"] = [a["algorithm_id"] in methods]
        out.append(a)
    return out


def write_piece_configs(settings, run, group):
    """Write one BEELINE config file per network and replicate and return their paths."""
    folder = Path(settings["config_dir"]) / run / group
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    paths = []
    for net, replicate in pieces(settings, run):
        config = {"input_settings": {"input_dir": settings["runs"][run]["input_dir"], "algorithms": algorithms(settings, group),
                                     "datasets": [{"dataset_id": net, "should_run": [True], "groundTruthNetwork": "GroundTruthNetwork.csv",
                                                   "runs": [{"run_id": replicate}]}]},
                  "output_settings": {"output_dir": settings["runs"][run]["output_dir"], "experiment_id": ""}}
        path = folder / f"{net}_{replicate}.yaml"
        with open(path, "w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        paths.append(path)
    return paths


def run_piece(config, python, env):
    """Run BEELINE for one config file. Returns its name and the methods without a result (BEELINE itself does not report a failed method)."""
    log = config.parent / "logs" / config.stem
    with open(f"{log}.out", "w") as out, open(f"{log}.err", "w") as err:
        subprocess.run([python, "BLRunner.py", "--config", str(config), "--yes", "--skip-populated"], cwd=CORE, env=env, stdout=out, stderr=err)
    settings = yaml.safe_load(config.read_text())
    dataset = settings["input_settings"]["datasets"][0]
    folder = Path(settings["output_settings"]["output_dir"]) / dataset["dataset_id"] / dataset["runs"][0]["run_id"]
    methods = [a["algorithm_id"] for a in settings["input_settings"]["algorithms"] if a["should_run"][0]]
    return config.stem, [m for m in methods if not (folder / m / "rankedEdges.csv").exists()]


def main():
    """List the tasks or run one of them."""
    args = sys.argv[1:]
    settings_file = next((a for a in args if a.endswith(".json")), str(HERE / "settings.json"))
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
    env = dict(os.environ, BEELINE_SETTINGS=settings_file)
    print(f"task {task}: run {run}, group {group} ({', '.join(settings['groups'][group]['methods'])}), {len(configs)} pieces, {workers} workers", flush=True)
    if "--dry_run" in args:
        for c in configs[:5]:
            print("dry run:", settings["environment"]["beeline_python"], "BLRunner.py --config", c, "--yes --skip-populated")
        return
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, missing in pool.map(lambda c: run_piece(c, settings["environment"]["beeline_python"], env), configs):
            print(f"{name}: {'ok' if not missing else 'FAILED: ' + ', '.join(missing)}", flush=True)
            if missing:
                failed.append(name)
    print(f"task {task}: {len(configs) - len(failed)} pieces ok, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(1)


# %% Main
if __name__ == "__main__":
    main()
