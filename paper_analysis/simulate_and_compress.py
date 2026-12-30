"""Simulate the replicates of one configuration and compress them into one archive (imported by the simulate_*.py scripts, not run on its own).

Used by: simulate_systems.py of heterogeneity_vs_regulation, causal_direction_inference and identifying_motifs, and
         extended_figures/drift_simulation/simulation_code/simulate_drift_systems.py. Each supplies its configurations and a function that
         simulates one replicate. Only needed to simulate from scratch.
Output : <output_dir>/<archive name>.tar.gz with the members <archive name>/system_<k>.csv, k = 0 .. n_replicates - 1, and manifest_<archive name>.csv.
         One member = the cells of one replicate: cell_id 0 .. 2 n_cells - 1, clone_id 0 .. n_cells - 1, replicate 1 / 2 (the two sisters),
         time_step 0 .. 48 (hourly after division), the gene columns.
Tasks  : the replicates of every configuration are cut into blocks of `replicates_per_task`; SLURM array task t runs block t (all blocks of
         configuration 0 first). A task simulates `workers` replicates at a time with `cores_per_worker` numba threads each.
Steps  : 1. replicate k -> <output_dir>/staging/<archive name>/system_<k>.csv, plus system_<k>.json (settings, run time). A finished replicate is
            skipped, so a stopped task can be resubmitted. The staging files are kept.
         2. The task that finds all replicates of its configuration finished writes the archive. A lock file makes sure that only one task does
            this; the lock of a stopped task expires after 30 minutes. An archive that is up to date is not written again.
"""
# %% Imports
import glob
import json
import math
import multiprocessing as mp
import os
import tarfile
import time
import uuid

import pandas as pd

# %% Settings
LOCK_EXPIRES = 30 * 60              # seconds; a packing task renews its lock after every replicate


# %% Functions
def read_settings(path, required):
    """The json settings of a figure; stops with a message if a required key is missing."""
    with open(path) as handle:
        settings = json.load(handle)
    settings = {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in settings.items()}      # $TWINFER_PROJECT_ROOT in paths
    unset = [k for k, v in settings.items() if isinstance(v, str) and "$" in v]
    if unset:
        raise SystemExit(f"{path}: {unset} contain an environment variable that is not set (source env.sh first)")
    missing = [k for k in required if k not in settings]
    if missing:
        raise SystemExit(f"{path}: missing setting(s) {missing}")
    return settings


def task_blocks(n_configurations, n_replicates, replicates_per_task):
    """[(configuration index, [replicate indices])], one entry per task."""
    blocks = []
    for c in range(n_configurations):
        for start in range(0, n_replicates, replicates_per_task):
            blocks.append((c, list(range(start, min(start + replicates_per_task, n_replicates)))))
    return blocks


def n_tasks(n_configurations, n_replicates, replicates_per_task):
    """Number of array tasks needed: configurations x ceil(replicates / replicates per task)."""
    return n_configurations * math.ceil(n_replicates / replicates_per_task)


def _one_replicate(job):
    """Worker: simulate replicate k unless its file exists; returns (k, minutes or None if skipped)."""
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
        json.dump(dict(info, archive=archive, replicate=k, minutes=minutes, cores=cores), handle, indent=1, default=str)
    return k, minutes


def archive_is_current(archive, files, output_dir):
    """True if <archive>.tar.gz and its manifest hold exactly these replicate files and no file is newer than the archive."""
    path, manifest = os.path.join(output_dir, f"{archive}.tar.gz"), os.path.join(output_dir, f"manifest_{archive}.csv")
    if not (os.path.exists(path) and os.path.exists(manifest)):
        return False
    packed = os.path.getmtime(path)
    return len(pd.read_csv(manifest)) == len(files) and all(os.path.getmtime(f) <= packed for f in files)


def take_lock(lock, owner):
    """Create the lock file with the id `owner` in it; a lock that was not renewed for LOCK_EXPIRES seconds (its task was stopped) is replaced.
    False if another task holds the lock."""
    for _ in range(2):
        try:
            with open(lock, "x") as handle:
                handle.write(owner)
                return True
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) < LOCK_EXPIRES:
                    return False
                expired = f"{lock}.expired_{uuid.uuid4().hex}"
                os.rename(lock, expired)                       # only one task can rename it
                os.remove(expired)
            except FileNotFoundError:                            # removed or replaced by another task in the meantime
                pass
    return False


def holds_lock(lock, owner):
    """True if the lock file exists and was made by `owner`."""
    try:
        with open(lock) as handle:
            return handle.read() == owner
    except FileNotFoundError:
        return False


def pack_if_complete(archive, n_replicates, output_dir):
    """Pack the staging files of one configuration into <output_dir>/<archive>.tar.gz once all n_replicates are there; an archive that is up to date is kept."""
    staging = os.path.join(output_dir, "staging", archive)
    files = [os.path.join(staging, f"system_{k}.csv") for k in range(n_replicates)]
    if not all(os.path.exists(f) for f in files):
        done = sum(os.path.exists(f) for f in files)
        print(f"{archive}: {done} of {n_replicates} replicates done; packing is left to the task that finishes the last one", flush=True)
        return False
    path = os.path.join(output_dir, f"{archive}.tar.gz")
    lock = os.path.join(output_dir, f"{archive}.pack.lock")
    if archive_is_current(archive, files, output_dir):
        print(f"{archive}: {path} is complete, not packed again", flush=True)
        return False
    owner = uuid.uuid4().hex
    if not take_lock(lock, owner):
        print(f"{archive}: another task is packing (lock {lock}). If that task was stopped, resubmit any task of {archive} "
              f"{LOCK_EXPIRES // 60} minutes after it stopped", flush=True)
        return False
    partial = f"{path}.partial_{owner}"                          # own name: two tasks can never write into the same file
    try:
        for leftover in glob.glob(glob.escape(path) + ".partial_*"):  # unfinished archives of stopped tasks
            os.remove(leftover)
        if archive_is_current(archive, files, output_dir):       # packed by another task just before the lock was taken
            return False
        rows = []
        with tarfile.open(partial, "w:gz", compresslevel=6) as tar:
            for k, f in enumerate(files):
                table = pd.read_csv(f, usecols=["clone_id", "cell_id"])
                tar.add(f, arcname=f"{archive}/system_{k}.csv")
                rows.append(dict(replicate=k, member=f"{archive}/system_{k}.csv", source_file=f, rows=len(table),
                                 clones=table.clone_id.nunique(), cells=table.cell_id.nunique()))
                if not holds_lock(lock, owner):
                    print(f"{archive}: another task took over the packing", flush=True)
                    return False
                os.utime(lock)                                   # renew the lock: this task is still packing
        os.replace(partial, path)
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, f"manifest_{archive}.csv"), index=False)
        print(f"{archive}: packed {len(rows)} replicates -> {path}", flush=True)
        return True
    finally:
        if os.path.exists(partial):
            os.remove(partial)
        if holds_lock(lock, owner):
            os.remove(lock)


def run_task(task, configurations, simulate_one, settings):
    """configurations: list of archive names; simulate_one(configuration index) -> function (k, raw folder) -> (csv path, info dict)."""
    n_replicates, per_task = int(settings["n_replicates"]), int(settings["replicates_per_task"])
    workers, cores = int(settings["workers"]), int(settings["cores_per_worker"])
    blocks = task_blocks(len(configurations), n_replicates, per_task)
    if not 0 <= task < len(blocks):
        raise SystemExit(f"task {task} is out of range: {len(configurations)} configurations x {math.ceil(n_replicates / per_task)} blocks = "
                         f"tasks 0-{len(blocks) - 1} (check --array of the launcher)")
    c, replicates = blocks[task]
    archive = configurations[c]
    staging = os.path.join(settings["output_dir"], "staging", archive)
    os.makedirs(staging, exist_ok=True)
    print(f"task {task}: {archive}, replicates {replicates[0]}-{replicates[-1]}, {workers} workers x {cores} cores -> {staging}", flush=True)
    jobs = [(simulate_one(c), archive, k, staging, cores) for k in replicates]
    with mp.Pool(min(workers, len(jobs))) as pool:
        for k, minutes in pool.imap_unordered(_one_replicate, jobs):
            print(f"   replicate {k}: " + ("exists, skipped" if minutes is None else f"{minutes} min"), flush=True)
    pack_if_complete(archive, n_replicates, settings["output_dir"])
