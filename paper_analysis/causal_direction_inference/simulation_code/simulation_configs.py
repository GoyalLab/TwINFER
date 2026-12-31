"""Settings of the four two-gene simulations of the causal_direction_inference figure.

Used by: simulate_replicates.py, which sets the number of clones per replicate (12,000) and the output folder.
Makes  : `get_base_configs()` returns the four configurations (a list of dictionaries, index = configuration number):
              0 X_rep_Y               X -| Y                  connectivity_matrix_X_rep_Y.txt                         parameter rows [4, 4]
              1 X_and_Y_both_repress  X -| Y and Y -| X       connectivity_matrix_X_and_Y_both_repress.txt            parameter rows [4, 4]
              2 X_rep_Y_Y_to_X        X -| Y and Y -> X       connectivity_matrix_X_represses_Y_Y_activates_X.txt     parameter rows [5, 5]
              3 X_and_Y               X -> Y and Y -> X       connectivity_matrix_X_and_Y.txt                         parameter rows [0, 0]
          The other two scenarios of the figure, X_Y (no interaction) and X_to_Y (X -> Y), are the single-state simulations of
          heterogeneity_vs_regulation (see README.md).
          Common settings: 1,500 h burn-in, twins simulated for 48 h after division
          and sampled every hour, additive multiple-interaction model.
          Rows of median_parameter.csv: 0 -> k_add 6 for every edge (activation); 4 -> k_add 0.8 for every edge (repression);
          5 -> k_add 6 for gene 1 and 0.8 for gene 2 (gene 1 = X is activated by Y with 6, gene 2 = Y is repressed by X with 0.8).
Input  : the connectivity matrices and median_parameter.csv in `path_to_input` (simulation_example_input_data/ of the repository).
Usage  : from simulation_configs import get_base_configs
          configs = get_base_configs(path_to_input, path_to_output, num_cores_available)
"""

# %% Settings
# configuration type -> (connectivity matrix, parameter row used for both genes, output folder name)
SCENARIOS = {
    "X_rep_Y":              ("connectivity_matrix_X_rep_Y.txt",                       4, "X_rep_Y"),
    "X_and_Y_both_repress": ("connectivity_matrix_X_and_Y_both_repress.txt",          4, "X_rep_Y_Y_rep_X"),
    "X_rep_Y_Y_to_X":       ("connectivity_matrix_X_represses_Y_Y_activates_X.txt",   5, "X_rep_Y_Y_to_X"),
    "X_and_Y":              ("connectivity_matrix_X_and_Y.txt",                       0, "X_to_Y_Y_to_X"),
}


# %% Functions
def get_base_configs(path_to_input, path_to_output, num_cores_available, n_cells=6000, burn_in=1500, twin_time=48):
    """The four configurations; `path_to_output` holds one sub-folder per configuration (third entry of SCENARIOS).
    n_cells, burn_in and twin_time are only changed for quick tests."""
    configs = []
    for name, (matrix, row, folder) in SCENARIOS.items():
        configs.append({
            'n_cells': n_cells,                                         # Number of cells before division (number of twin pairs)
            'simulation_time_before_division': burn_in,                 # Burn-in before division, long enough to reach steady state [hours]
            'twin_simulation_time_after_division': twin_time,           # Time the twins are simulated after division [hours]
            'twin_measurement_resolution': 1,                           # Time between two measurements of the twins [hours] (0 = birth)
            "path_to_connectivity_matrix": f"{path_to_input}/{matrix}", # GRN to simulate
            "param_csv": f"{path_to_input}/median_parameter.csv",       # Parameters of all genes and interaction terms
            "rows_to_use": [[row] * 2],                                 # Row of median_parameter.csv for gene 1 and gene 2
            "output_folder": f"{path_to_output}/{folder}",
            "log_file": f"{path_to_output}/logs/{name}.jsonl",
            "type": name,                                               # Scenario name; the script appends _replicate_<n> (it is part of the file name)
            "multiple_interaction_type": "additive",
            "number_of_parallel_parameters": 1,
            "number_of_cores_per_parameter": num_cores_available,
        })
    return configs
