"""Simulate the replicates of heterogeneity_vs_regulation: 100 replicates of 12,000 clones for each of six configurations.

Makes  : 0 X_Y   1 X_Y_low_k_on   2 X_Y_high_k_on   3 X_to_Y   4 X_to_Y_low_k_on   5 X_to_Y_high_k_on   (model: simulation_configs.py)
Input  : simulation_settings.json (paths, clones per replicate, replicates, workers; $TWINFER_PROJECT_ROOT and $TWINFER_CODE_ROOT are allowed in paths)
Output : <output_dir>/<configuration>.tar.gz, read by analysis_code/twin_coexpression_decomposition_z_scores.py; how the replicates are split
         over the SLURM tasks and packed: paper_analysis/simulate_and_compress.py
Design : both sisters start with the counts of the mother cell. With "divide_binomial": true in the settings (used by
         extended_figures/binomial_division) every mRNA and protein count of the mother is doubled and split binomially between the sisters.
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
# simulation_settings.json (the figure). extended_figures/binomial_division/simulation_code/binomial_settings.json (full path) runs the same six configurations with binomial division.
ARGS = sys.argv[1:]
SETTINGS_FILE = next((a for a in ARGS if a.endswith(".json")), "simulation_settings.json")
SETTINGS = read_settings(os.path.join(HERE, SETTINGS_FILE),
                         ["input_dir", "output_dir", "n_cells", "n_replicates", "replicates_per_task", "workers", "cores_per_worker"])
CONFIGS = get_base_configs(SETTINGS["input_dir"], SETTINGS["output_dir"], int(SETTINGS["cores_per_worker"]))
NAMES = [c["type"] for c in CONFIGS]                                   # archive names = configuration types
# division: identical sisters (default, the figure) or binomial partition of every mRNA / protein molecule count
# (settings "divide_binomial": true, "p_major": share of the larger daughter, 0.5 = unbiased).
DIVIDE_BINOMIAL = bool(SETTINGS.get("divide_binomial", False))
P_MAJOR = float(SETTINGS.get("p_major", 0.5))


# %% Functions
def seed_binomial_division(seed):
    """The package's divide_mother_cell_content always uses seed 101010, so every replicate would get the same random stream for its split.
    Replace it, in this process only, by the same function with the given seed (one seed per configuration and replicate)."""
    from twinfer.simulation import gillespie_simulations as gs
    original = getattr(gs, "_divide_mother_cell_content_original", gs.divide_mother_cell_content)
    gs._divide_mother_cell_content_original = original
    gs.divide_mother_cell_content = functools.partial(lambda *a, _seed, **kw: original(*a, **dict(kw, seed=_seed)), _seed=seed)


def simulate_replicate(c, k, raw):
    """Replicate k of configuration c: one simulation with n_cells clones, written into the folder raw; returns (file, settings)."""
    from twinfer.simulation.gillespie_simulations import process_param_set
    base = CONFIGS[c]
    config = dict(base, n_cells=int(SETTINGS["n_cells"]), type=f"{base['type']}_replicate_{k}", output_folder=raw,
                  log_file=os.path.join(raw, "log.jsonl"), save_before_division=False)
    if DIVIDE_BINOMIAL:
        seed = 202611290 + 1000 * c + k
        seed_binomial_division(seed)
        config.update(divide_binomial=True, p_major=P_MAJOR)
    rows = base["rows_to_use"][0]
    path = process_param_set(rows, "rows_" + "_".join(map(str, rows)), config)
    info = {key: config[key] for key in ("n_cells", "simulation_time_before_division", "twin_simulation_time_after_division",
                                         "twin_measurement_resolution", "rows_to_use", "path_to_connectivity_matrix", "param_csv",
                                         "multiple_interaction_type")}
    info.update(divide_binomial=DIVIDE_BINOMIAL, p_major=P_MAJOR if DIVIDE_BINOMIAL else None,
                division_seed=seed if DIVIDE_BINOMIAL else None)
    return path, info


# %% Main
if __name__ == "__main__":
    numbers = [a for a in ARGS if not a.endswith(".json")]
    task = int(numbers[0]) if numbers else int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_task(task, NAMES, lambda c: functools.partial(simulate_replicate, c), SETTINGS)
