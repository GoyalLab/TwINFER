"""Figure 4 (identifying_motifs): simulate the 100 systems of 12,000 clones of each of the three triplet motifs and store them as
<output_dir>/<motif>.tar.gz, the layout the analysis reads (analysis_code/twin_cross_correlation_z_scores_motifs_12k.py).

Motifs        : simulation_configs.py (index = motif): 0 fan_out   1 feed_forward   2 mutual_regulation. Parameter row 0 for every gene,
                6,000 h burn-in, twins for 48 h after division sampled hourly, additive model. Only n_cells (12,000, from the settings) and
                the output folder are set here.
Settings      : simulation_settings.json in this folder. Nothing is read from the environment except the SLURM array index.
Run           : sbatch run_simulate_12k_systems.sbatch; by hand: python simulate_12k_systems.py <task>.
Steps         : see paper_analysis/run_12k_systems.py.
Requires      : the twinfer package, numba, pandas.
"""
import functools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                               # simulation_configs.py
sys.path.insert(1, os.path.join(HERE, "..", ".."))                     # paper_analysis/run_12k_systems.py (shared runner)
from simulation_configs import get_base_configs
from run_12k_systems import read_settings, run_task

# [2026-11-29] the settings file can be named on the command line (python simulate_12k_systems.py [settings.json] [task]); default
# simulation_settings.json (the figure). fan_in_settings.json runs the fan-in motif with the same model.
ARGS = sys.argv[1:]
SETTINGS_FILE = next((a for a in ARGS if a.endswith(".json")), "simulation_settings.json")
# SETTINGS = read_settings(os.path.join(HERE, "simulation_settings.json"),   # [2026-11-29 replaced: settings file selectable]
SETTINGS = read_settings(os.path.join(HERE, SETTINGS_FILE),
                         ["input_dir", "output_dir", "n_cells", "n_systems", "systems_per_task", "workers", "cores_per_worker"])
CONFIGS = get_base_configs(SETTINGS["input_dir"], SETTINGS["output_dir"], int(SETTINGS["cores_per_worker"]), n_cells=int(SETTINGS["n_cells"]))
# NAMES = [c["type"] for c in CONFIGS]                                 # [2026-11-29 replaced: only the motifs listed in the settings]
CONFIGS = [c for c in CONFIGS if c["type"] in SETTINGS.get("configurations", ["fan_out", "feed_forward", "mutual_regulation"])]
NAMES = [c["type"] for c in CONFIGS]                                   # archive names = motif names of the analysis, in the order of MOTIFS


def simulate_system(c, k, raw):
    """System k of motif c: one simulation with n_cells clones, written into the folder raw; returns (file, settings)."""
    from twinfer.simulation.gillespie_simulations import process_param_set
    base = CONFIGS[c]
    config = dict(base, type=f"{base['type']}_system_{k}", output_folder=raw, log_file=os.path.join(raw, "figure_4.log"),
                  save_before_division=False)
    rows = base["rows_to_use"][0]
    path = process_param_set(rows, "rows_" + "_".join(map(str, rows)), config)
    info = {key: config[key] for key in ("n_cells", "simulation_time_before_division", "twin_simulation_time_after_division",
                                         "twin_measurement_resolution", "rows_to_use", "path_to_connectivity_matrix", "param_csv",
                                         "multiple_interaction_type")}
    return path, info


if __name__ == "__main__":
    # task = int(os.environ["SLURM_ARRAY_TASK_ID"]) if len(sys.argv) < 2 else int(sys.argv[1])   # [2026-11-29 replaced: + settings file]
    numbers = [a for a in ARGS if not a.endswith(".json")]
    task = int(numbers[0]) if numbers else int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_task(task, NAMES, lambda c: functools.partial(simulate_system, c), SETTINGS)
