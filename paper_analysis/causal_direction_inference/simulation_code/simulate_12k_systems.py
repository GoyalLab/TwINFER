"""Figure 2 (causal_direction_inference): simulate the 100 systems of 12,000 clones of the four scenarios simulated for this figure and store
them as <output_dir>/<scenario>.tar.gz, the layout the analysis reads (analysis_code/merged_replicates_12k.py and
cross_time_correlation_matrix_12k.py, --simulation-dir <folder holding merged_12k>).

Scenarios     : simulation_configs.py (unchanged; index = scenario):
                  0 A_rep_B (A -| B)   1 A_and_B_both_repress (A -| B, B -| A)   2 A_rep_B_B_to_A (A -| B, B -> A)   3 A_and_B (A -> B, B -> A)
                1,500 h burn-in, twins for 48 h after division sampled hourly, parameter rows of median_parameter.csv, additive model.
                Only n_cells (12,000, from the settings) and the output folder are set here.
                A_B and A_to_B are the heterogeneity_vs_regulation simulations: their archives are linked from figure_2_output_dir (see the settings) into
                output_dir, so the analysis finds all six scenarios in one folder.
Settings      : simulation_settings.json in this folder. Nothing is read from the environment except the SLURM array index.
Run           : sbatch run_simulate_12k_systems.sbatch; by hand: python simulate_12k_systems.py <task>.
Steps         : see paper_analysis/run_12k_systems.py.
Requires      : the twinfer package, numba, pandas.
"""
# %% Imports
import functools
import os
import sys

# %% Settings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                               # simulation_configs.py
sys.path.insert(1, os.path.join(HERE, "..", ".."))                     # paper_analysis/run_12k_systems.py (shared runner)
from simulation_configs import get_base_configs
from run_12k_systems import read_settings, run_task

SETTINGS = read_settings(os.path.join(HERE, "simulation_settings.json"),
                         ["input_dir", "output_dir", "figure_2_output_dir", "n_cells", "n_systems", "systems_per_task", "workers",
                          "cores_per_worker"])
CONFIGS = get_base_configs(SETTINGS["input_dir"], SETTINGS["output_dir"], int(SETTINGS["cores_per_worker"]), n_cells=int(SETTINGS["n_cells"]))
NAMES = [c["type"] for c in CONFIGS]                                   # archive names = scenario names of the analysis
FROM_FIGURE_2 = ["A_B", "A_to_B"]


# %% Functions
def simulate_system(c, k, raw):
    """System k of scenario c: one simulation with n_cells clones, written into the folder raw; returns (file, settings)."""
    from twinfer.simulation.gillespie_simulations import process_param_set
    base = CONFIGS[c]
    config = dict(base, type=f"{base['type']}_system_{k}", output_folder=raw, log_file=os.path.join(raw, "log.jsonl"),
                  save_before_division=False)
    rows = base["rows_to_use"][0]
    path = process_param_set(rows, "rows_" + "_".join(map(str, rows)), config)
    info = {key: config[key] for key in ("n_cells", "simulation_time_before_division", "twin_simulation_time_after_division",
                                         "twin_measurement_resolution", "rows_to_use", "path_to_connectivity_matrix", "param_csv",
                                         "multiple_interaction_type")}
    return path, info


def link_figure_2_archives():
    """Link A_B.tar.gz and A_to_B.tar.gz (and their manifests) of the heterogeneity_vs_regulation run into output_dir, once they exist there."""
    os.makedirs(SETTINGS["output_dir"], exist_ok=True)
    for name in FROM_FIGURE_2:
        for f in (f"{name}.tar.gz", f"manifest_{name}.csv"):
            source, link = os.path.join(SETTINGS["figure_2_output_dir"], f), os.path.join(SETTINGS["output_dir"], f)
            if os.path.exists(source) and not os.path.lexists(link):
                os.symlink(source, link)
                print(f"linked {link} -> {source}", flush=True)
            elif not os.path.exists(source):
                print(f"not linked yet (heterogeneity_vs_regulation archive missing): {source}", flush=True)


# %% Main
if __name__ == "__main__":
    task = int(os.environ["SLURM_ARRAY_TASK_ID"]) if len(sys.argv) < 2 else int(sys.argv[1])
    run_task(task, NAMES, lambda c: functools.partial(simulate_system, c), SETTINGS)
    link_figure_2_archives()
