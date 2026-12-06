"""Simulate the synthetic benchmark networks with 12,000 clones (twin pairs) each, one simulation per SLURM array task.

[2026-12-01] New script (the 6k scripts are unchanged). Same model and settings as the 6,000-clone simulations of the benchmark
(simulate_network_configurations_6k_clones.py and simulate_cyclic_networks.py), with 12,000 clones and 5 replicates:
  six_gene_random_networks      15 topologies (the five groups of NETWORK_SWEEP_GROUPS x 3 networks)
  cycle_chain_autoreg_networks  48 topologies (16 types x 3 networks)
  cycle_networks                the directed cycles of 3, 4, 5 and 6 genes (input_folder/cycle_networks/cycle_g<n>.txt)
Model   : the twinfer Gillespie simulator (twinfer.simulation.gillespie_simulations.process_param_set), additive combination of regulators,
          parameter row 0 of input_folder/parameters.csv for every gene, burn-in before the division from the settings (6000 h for every
          set; [2026-12-01] the 6k cycles of 3-5 genes had 1000 h, which is not steady, so they get 6000 h here), twins for 48 h after
          the division sampled hourly. No pre-division file is written (as in the earlier 12k run);
          the package still checks the steady state and writes a failed check to <set folder>/logs/error_log.jsonl.
          The network lists come from the 6k script (networks_of_set), so both use the same matrices in the same order.
Settings: simulation_settings_12k_clones.json in this folder (output folder, clones, replicates, sets, burn-in, threads). Nothing is read from
          the environment except SLURM_ARRAY_TASK_ID.
Jobs    : the sets in the order of the settings, then network (sorted file names), then replicate. Replicates: n_replicates, or per set /
          cycle in n_replicates_by_set [2026-12-01]. Default: 48 x 5 = 240 cycle_chain_autoreg, cycles 6 genes x 5 + (5, 4, 3 genes) x 10 = 35,
          15 x 5 = 75 six_gene = 350 simulations. One simulation per array task, except sims_per_task_by_set [2026-12-01]: the cycles of
          3-5 genes 2 per task, so 240 + 5 + 15 + 75 = 335 array tasks 0-334 (printed by the list command).
Output  : <output_root>/<set>/df_<network>_rep<k>_<timestamp>_ncells_12000_<network>_rep<k>_<id>.csv        (network sets)
          <output_root>/cyclic_g<n>/df_cyclic_g<n>_rep_<k>_<timestamp>_ncells_12000_cyclic_g<n>_rep_<k>_<id>.csv   (cycles)
          logs in <folder>/logs/; the file names match the patterns of analysis_code/run_twinfer.py (FILE and cycle_files).
Resuming: a simulation whose output file exists is skipped, so failed or timed-out tasks can be resubmitted (--array=<i>).
Run     : sbatch run_simulate_network_configurations_12k_clones.sbatch
          by hand: python simulate_network_configurations_12k_clones.py [settings.json] <task>     one simulation
                   python simulate_network_configurations_12k_clones.py [settings.json] list      the job list (task, set, network, replicate, done)
          A settings file other than simulation_settings_12k_clones.json (e.g. a small test) can be named first.
Runtime : measured on 52 cores: six_gene 12k 1.6 h median (2.4 h max, job 7592627), cycle of 6 genes 12k 2.1 h (job 7710579);
          cycle_chain_autoreg not run at 12k before (6k: about 0.6 h per simulation; 12k expected about 1.8 h). Peak memory about 28 GB.
Requires: twinfer, numba
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                               # the 6k script sits next to this one (also with python -I)
from simulate_network_configurations_6k_clones import INPUT_FOLDER, networks_of_set, output_exists  # noqa: E402

SETTING_KEYS = ["output_root", "n_clones", "first_replicate", "n_replicates", "sets", "cycle_sizes", "burnin_hours", "twin_hours",
                "twin_resolution_hours", "threads"]


def read_settings(path):
    """The settings json; stops if a setting is missing."""
    with open(path) as handle:
        settings = json.load(handle)
    missing = [k for k in SETTING_KEYS if k not in settings]
    if missing:
        sys.exit(f"{path}: missing settings {missing}")
    return settings


def replicates(settings, key):
    """[2026-12-01] Replicates of one set or cycle (key = set name or cycle_g<n>): n_replicates_by_set[key] if given, else n_replicates."""
    n = settings.get("n_replicates_by_set", {}).get(key, settings["n_replicates"])
    return range(settings["first_replicate"], settings["first_replicate"] + n)


def job_list(settings):
    """All simulations, in task order: dicts with set, name (network or cyclic_g<n>), matrix, replicate, label, folder, burn-in."""
    # reps = range(settings["first_replicate"], settings["first_replicate"] + settings["n_replicates"])   # [2026-12-01 replaced: replicates per set / cycle]
    jobs = []
    for set_name in settings["sets"]:
        if set_name == "cycle_networks":
            for n in settings["cycle_sizes"]:
                matrix = str(INPUT_FOLDER / "cycle_networks" / f"cycle_g{n}.txt")
                name = f"cyclic_g{n}"                                  # folder / label names of simulate_cyclic_networks.py
                # for rep in reps:   # [2026-12-01 replaced: replicates per cycle]
                for rep in replicates(settings, f"cycle_g{n}"):
                    # jobs.append(dict(set=set_name, name=name, matrix=matrix, replicate=rep, label=f"{name}_rep_{rep}",
                    #                  folder=os.path.join(settings["output_root"], name), burnin=settings["burnin_hours"][f"cycle_g{n}"]))   # [2026-12-01 replaced: + key]
                    jobs.append(dict(set=set_name, key=f"cycle_g{n}", name=name, matrix=matrix, replicate=rep, label=f"{name}_rep_{rep}",
                                     folder=os.path.join(settings["output_root"], name), burnin=settings["burnin_hours"][f"cycle_g{n}"]))
        else:
            for matrix in networks_of_set(set_name):
                net = os.path.basename(matrix)[:-4]
                # for rep in reps:   # [2026-12-01 replaced: replicates per set]
                for rep in replicates(settings, set_name):
                    # jobs.append(dict(set=set_name, name=net, matrix=matrix, replicate=rep, label=f"{net}_rep{rep}",
                    #                  folder=os.path.join(settings["output_root"], set_name), burnin=settings["burnin_hours"][set_name]))   # [2026-12-01 replaced: + key]
                    jobs.append(dict(set=set_name, key=set_name, name=net, matrix=matrix, replicate=rep, label=f"{net}_rep{rep}",
                                     folder=os.path.join(settings["output_root"], set_name), burnin=settings["burnin_hours"][set_name]))
    return jobs


def task_list(settings, jobs):
    """[2026-12-01] Array tasks = lists of jobs, run one after the other in one task. The jobs of each set or cycle (key = set name or
    cycle_g<n>, in job order) are cut into blocks of sims_per_task_by_set[key] (default 1). Default settings: the cycles of 3-5 genes in
    pairs, every other simulation alone."""
    per = settings.get("sims_per_task_by_set", {})
    tasks, i = [], 0
    while i < len(jobs):
        key = jobs[i]["key"]
        k = int(per.get(key, 1))
        block = [j for j in jobs[i:i + k] if j["key"] == key]          # a block never mixes two sets / cycles
        tasks.append(block)
        i += len(block)
    return tasks


def done(job):
    """True when the output file of the job exists (the two naming patterns of the 6k scripts)."""
    if job["set"] == "cycle_networks":
        return bool(glob.glob(os.path.join(job["folder"], f"df_*_{job['label']}_*.csv")))
    return output_exists(job["folder"], job["label"])


def simulate(job, settings):
    """Run one simulation (the config of the 6k scripts with n_clones clones and no pre-division file)."""
    from numba import set_num_threads
    from twinfer.simulation.gillespie_simulations import process_param_set, read_input_matrix
    if done(job):
        print(f"{job['label']}: exists, skipped", flush=True)
        return
    os.makedirs(os.path.join(job["folder"], "logs"), exist_ok=True)
    set_num_threads(int(settings["threads"]))
    n_genes, _ = read_input_matrix(job["matrix"])
    log_name = f"{job['name']}.log" if job["set"] == "cycle_networks" else f"{job['name']}.jsonl"     # as in the 6k scripts
    config = {
        "n_cells": int(settings["n_clones"]),
        "simulation_time_before_division": int(job["burnin"]),
        "twin_simulation_time_after_division": int(settings["twin_hours"]),
        "twin_measurement_resolution": int(settings["twin_resolution_hours"]),
        "path_to_connectivity_matrix": job["matrix"],
        "param_csv": str(INPUT_FOLDER / "parameters.csv"),
        "rows_to_use": [[0] * n_genes],
        "output_folder": job["folder"],
        "log_file": os.path.join(job["folder"], "logs", log_name),
        "type": job["label"],
        "combinatorial_interaction_type": "additive",
        "number_of_parallel_parameters": 1,
        "number_of_cores_per_parameter": int(settings["threads"]),
        "log_pi_on": False,
        "save_before_division": False,
    }
    print(f"{job['label']}: starting ({n_genes} genes, {config['n_cells']} clones, {config['simulation_time_before_division']} h burn-in, "
          f"{settings['threads']} threads) -> {job['folder']}", flush=True)
    print(f"{job['label']}: done -> {process_param_set([0] * n_genes, job['label'], config)}", flush=True)


def main():
    args = sys.argv[1:]
    settings_file = next((a for a in args if a.endswith(".json")), os.path.join(HERE, "simulation_settings_12k_clones.json"))
    settings = read_settings(settings_file if os.path.isabs(settings_file) else os.path.join(os.getcwd(), settings_file))
    jobs = job_list(settings)
    tasks = task_list(settings, jobs)                                   # [2026-12-01] one or more simulations per array task
    rest = [a for a in args if not a.endswith(".json")]
    if rest and rest[0] == "list":
        # print(f"{len(jobs)} simulations = array tasks 0-{len(jobs) - 1} ({settings_file})")   # [2026-12-01 replaced: tasks of several simulations]
        # for i, job in enumerate(jobs):
        #     print(f"{i}\t{job['set']}\t{job['name']}\trep{job['replicate']}\t{job['burnin']} h\t{'done' if done(job) else ''}")
        print(f"{len(jobs)} simulations in {len(tasks)} array tasks 0-{len(tasks) - 1} ({settings_file})")
        for i, task_jobs in enumerate(tasks):
            for job in task_jobs:
                print(f"{i}\t{job['set']}\t{job['name']}\trep{job['replicate']}\t{job['burnin']} h\t{'done' if done(job) else ''}")
        return
    task = int(rest[0]) if rest else int(os.environ["SLURM_ARRAY_TASK_ID"])
    # if not 0 <= task < len(jobs):   # [2026-12-01 replaced: tasks of several simulations]
    #     sys.exit(f"task {task} out of range: {len(jobs)} simulations (0-{len(jobs) - 1})")
    # print(f"task {task} of {len(jobs)} ({settings_file})", flush=True)
    # simulate(jobs[task], settings)
    if not 0 <= task < len(tasks):
        sys.exit(f"task {task} out of range: {len(tasks)} tasks (0-{len(tasks) - 1})")
    print(f"task {task} of {len(tasks)}: {len(tasks[task])} simulation(s) ({settings_file})", flush=True)
    for job in tasks[task]:
        simulate(job, settings)


if __name__ == "__main__":
    main()
