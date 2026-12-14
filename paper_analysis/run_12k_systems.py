"""run_12k_systems.py: shared runner of the 12,000-clone simulations of figures 2, 3 and 4: simulates systems of one configuration and stores them in the
archive layout the analyses read (<output_dir>/<archive name>.tar.gz, members <archive name>/system_<k>.csv, k = 0 .. n_systems - 1).

Used by  : heterogeneity_vs_regulation/simulation_code/simulate_12k_systems.py, extended_figures/drift_simulation/simulation_code/simulate_drift_12k_systems.py,
           causal_direction_inference/simulation_code/simulate_12k_systems.py, identifying_motifs/simulation_code/simulate_12k_systems.py.
           Each of those supplies the configurations and a function that simulates one system; this module does the rest.
Tasks    : the systems of every configuration are cut into blocks of `systems_per_task`; task t = block t of the configurations in order
           (configuration 0 blocks first). One SLURM array task runs one task. Inside a task `workers` processes simulate one system each,
           with `cores_per_worker` numba threads.
Steps    : 1. system k -> <output_dir>/staging/<archive name>/system_<k>.csv (written as .tmp and renamed when complete; an existing
              system file is skipped, so a stopped task can be resubmitted), plus system_<k>.json (settings, run time).
           2. The task that finds all n_systems files of its configuration present packs them, in order k = 0, 1, ..., into
              <output_dir>/<archive name>.tar.gz (written as .partial, renamed when complete) and writes manifest_<archive name>.csv.
              A lock file (<archive name>.pack.lock, created exclusively) makes sure only one task packs; it is removed afterwards.
              The staging files are kept (they are the raw simulations).
Archive  : member = the simulator's table of one system: cell_id 0 .. 2 n_cells - 1, clone_id 0 .. n_cells - 1, replicate 1 / 2 (the two
           sisters), time_step 0 .. 48 (hourly after division), the gene columns. This is the layout of the stored merged_12k archives.
"""
# %% Imports
import json
import math
import multiprocessing as mp
import os
import tarfile
import time

import pandas as pd


# %% Functions
def read_settings(path, required):
    """The json settings of a figure; stops with a message if a required key is missing."""
    with open(path) as handle:
        settings = json.load(handle)
    missing = [k for k in required if k not in settings]
    if missing:
        raise SystemExit(f"{path}: missing setting(s) {missing}")
    if "/yscher/" in os.path.realpath(settings["output_dir"]):
        raise SystemExit(f"output_dir is (a link into) yscher's folder: {settings['output_dir']}; choose a new folder")
    return settings


def task_blocks(n_configurations, n_systems, systems_per_task):
    """[(configuration index, [system indices])], one entry per task."""
    blocks = []
    for c in range(n_configurations):
        for start in range(0, n_systems, systems_per_task):
            blocks.append((c, list(range(start, min(start + systems_per_task, n_systems)))))
    return blocks


def n_tasks(n_configurations, n_systems, systems_per_task):
    """Number of array tasks needed: configurations x ceil(systems / systems per task)."""
    return n_configurations * math.ceil(n_systems / systems_per_task)


def _one_system(job):
    """Worker: simulate system k unless its file exists; returns (k, minutes or None if skipped)."""
    simulate_one, archive, k, staging, cores = job
    target = os.path.join(staging, f"system_{k}.csv")
    if os.path.exists(target):
        return k, None
    from numba import set_num_threads
    set_num_threads(cores)
    raw = os.path.join(staging, f"raw_system_{k}")          # the simulator writes its own file name here
    os.makedirs(raw, exist_ok=True)
    t0 = time.time()
    path, info = simulate_one(k, raw)
    os.replace(path, target + ".tmp")
    os.replace(target + ".tmp", target)
    minutes = round((time.time() - t0) / 60, 2)
    with open(os.path.join(staging, f"system_{k}.json"), "w") as handle:
        json.dump(dict(info, archive=archive, system=k, minutes=minutes, cores=cores), handle, indent=1, default=str)
    return k, minutes


def pack_if_complete(archive, n_systems, output_dir):
    """Pack the staging files of one configuration into <output_dir>/<archive>.tar.gz once all n_systems are there."""
    staging = os.path.join(output_dir, "staging", archive)
    files = [os.path.join(staging, f"system_{k}.csv") for k in range(n_systems)]
    if not all(os.path.exists(f) for f in files):
        done = sum(os.path.exists(f) for f in files)
        print(f"{archive}: {done} of {n_systems} systems done; packing is left to the task that finishes the last one", flush=True)
        return False
    path = os.path.join(output_dir, f"{archive}.tar.gz")
    lock = os.path.join(output_dir, f"{archive}.pack.lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print(f"{archive}: another task is packing (lock {lock})", flush=True)
        return False
    try:
        rows = []
        with tarfile.open(path + ".partial", "w:gz", compresslevel=6) as tar:
            for k, f in enumerate(files):
                table = pd.read_csv(f, usecols=["clone_id", "cell_id"])
                tar.add(f, arcname=f"{archive}/system_{k}.csv")
                rows.append(dict(system=k, member=f"{archive}/system_{k}.csv", source_file=f, rows=len(table),
                                 clones=table.clone_id.nunique(), cells=table.cell_id.nunique()))
        os.replace(path + ".partial", path)
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, f"manifest_{archive}.csv"), index=False)
        print(f"{archive}: packed {len(rows)} systems -> {path}", flush=True)
        return True
    finally:
        os.remove(lock)


def run_task(task, configurations, simulate_one, settings):
    """configurations: list of archive names; simulate_one(configuration index) -> function (k, raw folder) -> (csv path, info dict)."""
    n_systems, per_task = int(settings["n_systems"]), int(settings["systems_per_task"])
    workers, cores = int(settings["workers"]), int(settings["cores_per_worker"])
    blocks = task_blocks(len(configurations), n_systems, per_task)
    if not 0 <= task < len(blocks):
        raise SystemExit(f"task {task} is out of range: {len(configurations)} configurations x {math.ceil(n_systems / per_task)} blocks = "
                         f"tasks 0-{len(blocks) - 1} (check --array of the launcher)")
    c, systems = blocks[task]
    archive = configurations[c]
    staging = os.path.join(settings["output_dir"], "staging", archive)
    os.makedirs(staging, exist_ok=True)
    print(f"task {task}: {archive}, systems {systems[0]}-{systems[-1]}, {workers} workers x {cores} cores -> {staging}", flush=True)
    jobs = [(simulate_one(c), archive, k, staging, cores) for k in systems]
    with mp.Pool(min(workers, len(jobs))) as pool:
        for k, minutes in pool.imap_unordered(_one_system, jobs):
            print(f"   system {k}: " + ("exists, skipped" if minutes is None else f"{minutes} min"), flush=True)
    pack_if_complete(archive, n_systems, settings["output_dir"])
