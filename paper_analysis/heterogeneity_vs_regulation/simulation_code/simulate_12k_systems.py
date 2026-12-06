"""Figure 2 (heterogeneity_vs_regulation): simulate the 100 systems of 12,000 clones of each of the six configurations and store them as
<output_dir>/<configuration>.tar.gz, the layout the analysis reads (analysis_code/twin_covariance_decomposition_z_scores.py --simulation-dir
<folder holding merged_12k>).

Configurations: simulation_configs.py (unchanged; index = configuration):
                  0 A_B   1 A_B_low_k_on   2 A_B_high_k_on   3 A_to_B   4 A_to_B_low_k_on   5 A_to_B_high_k_on
                1,000 h burn-in, twins for 48 h after division sampled hourly, parameter rows of median_parameter.csv, additive model.
                Only n_cells (12,000, from the settings) and the output folder are set here. The drift scenarios are simulated separately
                (paper_analysis/extended_figures/drift_simulation/simulation_code/simulate_drift_12k_systems.py).
Settings      : simulation_settings.json in this folder (input_dir, output_dir, n_cells, n_systems, systems_per_task, workers,
                cores_per_worker). Nothing is read from the environment except the SLURM array index.
                [2026-11-29] binomial_settings.json (run_simulate_binomial_12k_systems.sbatch): the same six configurations with binomial
                division ("divide_binomial": true, "p_major": 0.5): at division every mRNA and protein count of the mother is doubled
                and split binomially between the sisters, instead of both sisters getting the mother's counts. The split is seeded per
                configuration and system (202611290 + 1000 c + k), replacing the package's fixed seed 101010 (see seed_binomial_division).
Run           : sbatch run_simulate_12k_systems.sbatch (one array task per block of systems); by hand: python simulate_12k_systems.py <task>.
Steps         : see paper_analysis/run_12k_systems.py (system files in <output_dir>/staging/<configuration>/, packed into the archive
                by the task that finishes the last system of a configuration).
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
# simulation_settings.json (the figure). binomial_settings.json runs the same six configurations with binomial division.
ARGS = sys.argv[1:]
SETTINGS_FILE = next((a for a in ARGS if a.endswith(".json")), "simulation_settings.json")
# SETTINGS = read_settings(os.path.join(HERE, "simulation_settings.json"),   # [2026-11-29 replaced: settings file selectable]
SETTINGS = read_settings(os.path.join(HERE, SETTINGS_FILE),
                         ["input_dir", "output_dir", "n_cells", "n_systems", "systems_per_task", "workers", "cores_per_worker"])
CONFIGS = get_base_configs(SETTINGS["input_dir"], SETTINGS["output_dir"], int(SETTINGS["cores_per_worker"]))
NAMES = [c["type"] for c in CONFIGS]                                   # archive names = configuration types
# [2026-11-29] division: identical sisters (default, the figure) or binomial partition of every mRNA / protein molecule count
# (settings "divide_binomial": true, "p_major": share of the larger daughter, 0.5 = unbiased).
DIVIDE_BINOMIAL = bool(SETTINGS.get("divide_binomial", False))
P_MAJOR = float(SETTINGS.get("p_major", 0.5))


def seed_binomial_division(seed):
    """The package's divide_mother_cell_content always uses seed 101010, so every system would get the same random stream for its split.
    Replace it, in this process only, by the same function with the given seed (one seed per configuration and system)."""
    from twinfer.simulation import gillespie_simulations as gs
    original = getattr(gs, "_divide_mother_cell_content_original", gs.divide_mother_cell_content)
    gs._divide_mother_cell_content_original = original
    gs.divide_mother_cell_content = functools.partial(lambda *a, _seed, **kw: original(*a, **dict(kw, seed=_seed)), _seed=seed)


def simulate_system(c, k, raw):
    """System k of configuration c: one simulation with n_cells clones, written into the folder raw; returns (file, settings)."""
    from twinfer.simulation.gillespie_simulations import process_param_set
    base = CONFIGS[c]
    config = dict(base, n_cells=int(SETTINGS["n_cells"]), type=f"{base['type']}_system_{k}", output_folder=raw,
                  log_file=os.path.join(raw, "log.jsonl"), save_before_division=False)
    if DIVIDE_BINOMIAL:                                                 # [2026-11-29]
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


if __name__ == "__main__":
    # task = int(os.environ["SLURM_ARRAY_TASK_ID"]) if len(sys.argv) < 2 else int(sys.argv[1])   # [2026-11-29 replaced: + settings file]
    numbers = [a for a in ARGS if not a.endswith(".json")]
    task = int(numbers[0]) if numbers else int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_task(task, NAMES, lambda c: functools.partial(simulate_system, c), SETTINGS)
