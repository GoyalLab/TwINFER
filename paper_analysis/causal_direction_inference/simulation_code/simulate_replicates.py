"""Simulate the replicates of causal_direction_inference: 100 replicates of 12,000 clones for each of four scenarios.

Makes  : 0 X_rep_Y (X -| Y)   1 X_and_Y_both_repress (X -| Y, Y -| X)   2 X_rep_Y_Y_to_X (X -| Y, Y -> X)   3 X_and_Y (X -> Y, Y -> X)
         (model: simulation_configs.py). X_Y and X_to_Y are simulated by heterogeneity_vs_regulation; their archives are linked into output_dir.
Input  : simulation_settings.json (paths, clones per replicate, replicates, workers; $TWINFER_PROJECT_ROOT and $TWINFER_CODE_ROOT are allowed in paths)
Output : <output_dir>/<scenario>.tar.gz, read by the scripts of analysis_code/; how the replicates are split over the SLURM tasks and packed:
         paper_analysis/simulate_and_compress.py
Run    : sbatch run_simulate_replicates.sbatch; by hand: python3 simulate_replicates.py <task>
"""
# %% Imports
import functools
import os
import sys

# %% Settings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                               # simulation_configs.py
sys.path.insert(1, os.path.join(HERE, "..", ".."))                     # paper_analysis/simulate_and_compress.py (shared runner)
from simulation_configs import get_base_configs
from simulate_and_compress import read_settings, run_task

SETTINGS = read_settings(os.path.join(HERE, "simulation_settings.json"),
                         ["input_dir", "output_dir", "heterogeneity_output_dir", "n_cells", "n_replicates", "replicates_per_task", "workers",
                          "cores_per_worker"])
CONFIGS = get_base_configs(SETTINGS["input_dir"], SETTINGS["output_dir"], int(SETTINGS["cores_per_worker"]), n_cells=int(SETTINGS["n_cells"]))
NAMES = [c["type"] for c in CONFIGS]                                   # archive names = scenario names of the analysis
FROM_HETEROGENEITY_VS_REGULATION = ["X_Y", "X_to_Y"]


# %% Functions
def simulate_replicate(c, k, raw):
    """Replicate k of scenario c: one simulation with n_cells clones, written into the folder raw; returns (file, settings)."""
    from twinfer.simulation.gillespie_simulations import process_param_set
    base = CONFIGS[c]
    config = dict(base, type=f"{base['type']}_replicate_{k}", output_folder=raw, log_file=os.path.join(raw, "log.jsonl"),
                  save_before_division=False)
    rows = base["rows_to_use"][0]
    path = process_param_set(rows, "rows_" + "_".join(map(str, rows)), config)
    info = {key: config[key] for key in ("n_cells", "simulation_time_before_division", "twin_simulation_time_after_division",
                                         "twin_measurement_resolution", "rows_to_use", "path_to_connectivity_matrix", "param_csv",
                                         "multiple_interaction_type")}
    return path, info


def link_heterogeneity_archives():
    """Link X_Y.tar.gz and X_to_Y.tar.gz (and their manifests) of the heterogeneity_vs_regulation run into output_dir, once they exist there."""
    os.makedirs(SETTINGS["output_dir"], exist_ok=True)
    for name in FROM_HETEROGENEITY_VS_REGULATION:
        for f in (f"{name}.tar.gz", f"manifest_{name}.csv"):
            source, link = os.path.join(SETTINGS["heterogeneity_output_dir"], f), os.path.join(SETTINGS["output_dir"], f)
            if os.path.exists(source) and not os.path.lexists(link):
                os.symlink(source, link)
                print(f"linked {link} -> {source}", flush=True)
            elif not os.path.exists(source):
                print(f"not linked yet (heterogeneity_vs_regulation archive missing): {source}", flush=True)


# %% Main
if __name__ == "__main__":
    task = int(os.environ["SLURM_ARRAY_TASK_ID"]) if len(sys.argv) < 2 else int(sys.argv[1])
    run_task(task, NAMES, lambda c: functools.partial(simulate_replicate, c), SETTINGS)
    link_heterogeneity_archives()
