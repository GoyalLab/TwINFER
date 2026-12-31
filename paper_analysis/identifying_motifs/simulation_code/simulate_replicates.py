"""Simulate the replicates of identifying_motifs: 100 replicates of 12,000 clones for each of three motifs.

Makes  : 0 fan_out   1 feed_forward   2 mutual_regulation   (model: simulation_configs.py)
Input  : simulation_settings.json (paths, clones per replicate, replicates, workers; $TWINFER_PROJECT_ROOT and $TWINFER_CODE_ROOT are allowed in paths)
Output : <output_dir>/<motif>.tar.gz, read by analysis_code/score_motifs.py; how the replicates are split over the SLURM tasks and packed:
         paper_analysis/simulate_and_compress.py
Run    : sbatch run_simulate_replicates.sbatch; by hand: python3 simulate_replicates.py [settings.json] <task>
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

# the settings file can be named on the command line (python3 simulate_replicates.py [settings.json] [task]); default
# simulation_settings.json (the figure). extended_figures/comparison_fan_in/simulation_code/fan_in_settings.json (absolute path as argument) runs the fan-in motif with the same model.
ARGS = sys.argv[1:]
SETTINGS_FILE = next((a for a in ARGS if a.endswith(".json")), "simulation_settings.json")
SETTINGS = read_settings(os.path.join(HERE, SETTINGS_FILE),
                         ["input_dir", "output_dir", "n_cells", "n_replicates", "replicates_per_task", "workers", "cores_per_worker"])
CONFIGS = get_base_configs(SETTINGS["input_dir"], SETTINGS["output_dir"], int(SETTINGS["cores_per_worker"]), n_cells=int(SETTINGS["n_cells"]))
CONFIGS = [c for c in CONFIGS if c["type"] in SETTINGS.get("configurations", ["fan_out", "feed_forward", "mutual_regulation"])]
NAMES = [c["type"] for c in CONFIGS]                                   # archive names = motif names of the analysis, in the order of MOTIFS


# %% Functions
def simulate_replicate(c, k, raw):
    """Replicate k of motif c: one simulation with n_cells clones, written into the folder raw; returns (file, settings)."""
    from twinfer.simulation.gillespie_simulations import process_param_set
    base = CONFIGS[c]
    config = dict(base, type=f"{base['type']}_replicate_{k}", output_folder=raw, log_file=os.path.join(raw, "motifs.log"),
                  save_before_division=False)
    rows = base["rows_to_use"][0]
    path = process_param_set(rows, "rows_" + "_".join(map(str, rows)), config)
    info = {key: config[key] for key in ("n_cells", "simulation_time_before_division", "twin_simulation_time_after_division",
                                         "twin_measurement_resolution", "rows_to_use", "path_to_connectivity_matrix", "param_csv",
                                         "multiple_interaction_type")}
    return path, info


# %% Main
if __name__ == "__main__":
    numbers = [a for a in ARGS if not a.endswith(".json")]
    task = int(numbers[0]) if numbers else int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_task(task, NAMES, lambda c: functools.partial(simulate_replicate, c), SETTINGS)
