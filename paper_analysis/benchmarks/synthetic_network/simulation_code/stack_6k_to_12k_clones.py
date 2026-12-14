"""Make 12,000-clone systems by stacking two independent 6,000-clone simulations of the same network (replicates 5-9 of the 12k set).

New script. Why: the 6k benchmark simulations have 10 replicates per network with the 6000 h burn-in; two of them stacked are
one 12,000-clone system (the clones never interact and the replicates are independent draws: same-row Spearman ~0, exact-match rate equal
to chance, checked on grn_n10_e20_c8_a5_pos50_rep0 reps 0 and 1). Replicates 0-4 of the 12k set are new 12k simulations
(simulate_network_configurations_12k_clones.py); these stacked systems are replicates 5-9.
Sets    : cycle_chain_autoreg_networks (48 networks), six_gene_random_networks (15), cyclic_g6; 5 pairs each (6k replicates 0+1 ... 8+9)
          = 240 + 75 + 5 = 320 systems. The cycles of 3-5 genes are NOT stacked (their 6k runs used a 1000 h burn-in).
Layout  : identical to a file written by the simulator for 12,000 clones: same columns in the same order; clone_id of pair file A as is,
          of pair file B + 6000; cell_id = (replicate - 1) x 12000 + clone_id (cells 0-11999 = sister 1, 12000-23999 = sister 2);
          rows sorted by cell_id, then time_step. File names as the new 12k simulations, so analysis_code/run_twinfer.py reads them:
            <output_root>/<set>/df_<net>_rep<k>_<timestamp>_ncells_12000_<net>_rep<k>_<id>.csv
            <output_root>/cyclic_g6/df_cyclic_g6_rep_<k>_<timestamp>_ncells_12000_cyclic_g6_rep_<k>_<id>.csv
          (<id> = first 8 hex digits of the md5 of the two source file names). Written to a temporary name and renamed when complete.
Record  : <folder>/logs/stacked_<label>.json per system: the two source files, their row / clone counts and the output file.
Checks  : each source has exactly n_clones_per_source clones with sisters 1 and 2 at every time step and the simulator's cell / clone /
          sister mapping; both sources have the same columns and time steps; exactly one source file per (network, replicate)
          (a duplicate stops the script); the output has 2 x n clones x n time steps rows.
Settings: stacking_settings_12k_clones.json in this folder (sources, output_root, pairs, first_stacked_replicate, n_tasks).
Run     : sbatch run_stack_6k_to_12k_clones.sbatch   (array 0-(n_tasks - 1)); by hand: python stack_6k_to_12k_clones.py [settings.json] <task>
          python stack_6k_to_12k_clones.py [settings.json] list    (system, sources, done). Resumable: an existing output is skipped.
Requires: numpy, pandas
"""
# %% Imports
import glob
import hashlib
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# %% Settings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                               # the 6k script sits next to this one (also with python -I)
from simulate_network_configurations_6k_clones import networks_of_set  # noqa: E402

SETTING_KEYS = ["sources", "output_root", "pairs", "first_stacked_replicate", "n_clones_per_source", "n_tasks"]


# %% Functions
def read_settings(path):
    """Read the settings json and stop with a message if a required key is missing."""
    with open(path) as handle:
        settings = json.load(handle)
    missing = [k for k in SETTING_KEYS if k not in settings]
    if missing:
        sys.exit(f"{path}: missing settings {missing}")
    return settings


def source_file(folder, set_name, name, rep):
    """The one 6k file of (network or cycle, replicate); stops on none or several (stale duplicates must not be stacked silently)."""
    if set_name == "cyclic_g6":
        pattern, check = os.path.join(folder, f"df_*_{name}_rep_{rep}_*.csv"), re.compile(rf"_{name}_rep_{rep}_[0-9a-fA-F]+\.csv$")
    else:
        pattern = os.path.join(folder, f"df_{name}_rep{rep}_*_{name}_rep{rep}_*.csv")
        check = re.compile(rf"^df_{re.escape(name)}_rep{rep}_\d{{8}}_\d{{6}}_ncells_\d+_{re.escape(name)}_rep{rep}_[0-9a-fA-F]+\.csv$")
    files = [f for f in glob.glob(pattern) if check.search(os.path.basename(f))]
    if len(files) != 1:
        sys.exit(f"{set_name} {name} replicate {rep}: expected one 6k file, found {len(files)}: {files}")
    return files[0]


def system_list(settings):
    """All stacked systems: dicts with set, name, label, replicate, folder, sources (A, B)."""
    systems = []
    for set_name, folder in settings["sources"].items():
        if set_name == "cyclic_g6":
            names, out_folder = ["cyclic_g6"], os.path.join(settings["output_root"], "cyclic_g6")
        else:
            names, out_folder = [os.path.basename(p)[:-4] for p in networks_of_set(set_name)], os.path.join(settings["output_root"], set_name)
        for name in names:
            for i, (a, b) in enumerate(settings["pairs"]):
                k = settings["first_stacked_replicate"] + i
                label = f"{name}_rep_{k}" if set_name == "cyclic_g6" else f"{name}_rep{k}"
                systems.append(dict(set=set_name, name=name, replicate=k, label=label, folder=out_folder,
                                    sources=(source_file(folder, set_name, name, a), source_file(folder, set_name, name, b))))
    return systems


def done(system):
    """True if the system's folder already holds its stacked table."""
    return bool(glob.glob(os.path.join(system["folder"], f"df_*{system['label']}_*.csv")))


def read_source(path, n):
    """One 6k file, checked against the simulator's layout (n clones, sisters 1 / 2, cell_id = (replicate - 1) n + clone_id)."""
    d = pd.read_csv(path)
    times = np.sort(d.time_step.unique())
    problems = []
    if d.clone_id.nunique() != n or d.clone_id.min() != 0 or d.clone_id.max() != n - 1:
        problems.append(f"clone_id is not 0..{n - 1}")
    if set(d.replicate.unique()) != {1, 2}:
        problems.append("sisters are not 1 and 2")
    if len(d) != 2 * n * len(times):
        problems.append(f"{len(d)} rows, expected {2 * n * len(times)}")
    if not (d.cell_id == (d.replicate - 1) * n + d.clone_id).all():
        problems.append("cell_id does not follow (replicate - 1) n + clone_id")
    if problems:
        sys.exit(f"{path}: " + "; ".join(problems))
    return d, times


def stack(system, settings):
    """Write the stacked 12k file of one system (temporary name, renamed when complete) and its record."""
    if done(system):
        print(f"{system['label']}: exists, skipped", flush=True)
        return
    n = int(settings["n_clones_per_source"])
    (pa, pb) = system["sources"]
    a, ta = read_source(pa, n)
    b, tb = read_source(pb, n)
    if list(a.columns) != list(b.columns) or not np.array_equal(ta, tb):
        sys.exit(f"{system['label']}: the two sources differ in columns or time steps")
    b = b.copy()
    b["clone_id"] = b["clone_id"] + n                                   # clones of B follow those of A
    out = pd.concat([a, b], ignore_index=True)
    out["cell_id"] = (out["replicate"] - 1) * (2 * n) + out["clone_id"]   # simulator layout for 2n clones
    out = out.sort_values(["cell_id", "time_step"], kind="stable").reset_index(drop=True)
    assert len(out) == 2 * (2 * n) * len(ta) and out.clone_id.nunique() == 2 * n
    assert out.groupby(["clone_id", "time_step"]).replicate.nunique().eq(2).all()
    os.makedirs(os.path.join(system["folder"], "logs"), exist_ok=True)
    stamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    tag = hashlib.md5((os.path.basename(pa) + os.path.basename(pb)).encode()).hexdigest()[:8]
    name = f"df_{system['label']}_{stamp}_ncells_{2 * n}_{system['label']}_{tag}.csv"
    final = os.path.join(system["folder"], name)
    tmp = os.path.join(system["folder"], f".tmp_{name}")
    out.to_csv(tmp, index=False)
    os.replace(tmp, final)
    record = dict(label=system["label"], set=system["set"], network=system["name"], stacked_replicate=system["replicate"], output=name,
                  sources=[dict(file=os.path.basename(p), rows=len(d), clones=int(d.clone_id.nunique())) for p, d in ((pa, a), (pb, b))],
                  rows=len(out), clones=int(out.clone_id.nunique()), time_steps=[int(ta.min()), int(ta.max())],
                  rule="clone_id of B + n; cell_id = (replicate - 1) * 2n + clone_id; sorted by cell_id, time_step", made=stamp)
    with open(os.path.join(system["folder"], "logs", f"stacked_{system['label']}.json"), "w") as handle:
        json.dump(record, handle, indent=1)
    print(f"{system['label']}: done -> {name} ({len(out)} rows, {out.clone_id.nunique()} clones)", flush=True)


def main():
    """Command line entry point of the script: make 12,000-clone systems by stacking two independent 6,000-clone simulations of the same network (replicates 5-9 of the 12k set)."""
    args = sys.argv[1:]
    settings_file = next((a for a in args if a.endswith(".json")), os.path.join(HERE, "stacking_settings_12k_clones.json"))
    settings = read_settings(settings_file if os.path.isabs(settings_file) else os.path.join(os.getcwd(), settings_file))
    systems = system_list(settings)
    rest = [a for a in args if not a.endswith(".json")]
    if rest and rest[0] == "list":
        print(f"{len(systems)} stacked systems over {settings['n_tasks']} tasks ({settings_file})")
        for i, s in enumerate(systems):
            print(f"{i % settings['n_tasks']}\t{s['set']}\t{s['label']}\t{os.path.basename(s['sources'][0])}\t{os.path.basename(s['sources'][1])}\t{'done' if done(s) else ''}")
        return
    task = int(rest[0]) if rest else int(os.environ["SLURM_ARRAY_TASK_ID"])
    if not 0 <= task < settings["n_tasks"]:
        sys.exit(f"task {task} out of range: n_tasks = {settings['n_tasks']}")
    mine = systems[task::settings["n_tasks"]]
    print(f"task {task}: {len(mine)} of {len(systems)} systems ({settings_file})", flush=True)
    for s in mine:
        stack(s, settings)


# %% Main
if __name__ == "__main__":
    main()
