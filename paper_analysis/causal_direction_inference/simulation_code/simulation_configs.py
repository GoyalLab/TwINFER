"""Settings of the four two-gene simulations of the causal_direction_inference figure that were run for figure 2 (figure_3_1k).

Figure  : causal_direction_inference. Used by `simulate_causal_direction_scenarios.py`, which runs them.
Content : `get_base_configs()` returns the four configurations (a list of dictionaries, index = configuration number):
              0 A_rep_B               A -| B                  connectivity_matrix_A_rep_B.txt                         parameter rows [4, 4]
              1 A_and_B_both_repress  A -| B and B -| A       connectivity_matrix_A_and_B_both_repress.txt            parameter rows [4, 4]
              2 A_rep_B_B_to_A        A -| B and B -> A       connectivity_matrix_A_represses_B_B_activates_A.txt     parameter rows [5, 5]
              3 A_and_B               A -> B and B -> A       connectivity_matrix_A_and_B.txt                         parameter rows [0, 0]
          The other two scenarios of the figure, A_B (no interaction) and A_to_B (A -> B), are the single-state simulations of
          heterogeneity_vs_regulation (symlinked in simulation_data/, see README.md).
          The folder each type is written to (`OUTPUT_FOLDER`) is NOT the type name for three of them: the data set was named by its
          connectivity matrix, the file names by the scenario. The analysis looks the files up by folder AND type string (analysis_code/).
          Common settings: 6,000 cells before division (= 6,000 twin pairs), 1,500 h burn-in, twins simulated for 48 h after division
          and sampled every hour, additive multiple-interaction model, one numba thread per replicate in the original run.
          Rows of median_parameter.csv: 0 -> k_add 6 for every edge (activation); 4 -> k_add 0.8 for every edge (repression);
          5 -> k_add 6 for gene 1 and 0.8 for gene 2 (gene 1 = A is activated by B with 6, gene 2 = B is repressed by A with 0.8).
Inputs  : the connectivity matrices and median_parameter.csv in `path_to_input` (the input_folder of the figure).
Usage   : from simulation_configs import get_base_configs, OUTPUT_FOLDER
          configs = get_base_configs(path_to_input, path_to_output, num_cores_available)
"""

# %% Settings
# configuration type -> (connectivity matrix, parameter row used for both genes, output folder name)
SCENARIOS = {
    "A_rep_B":              ("connectivity_matrix_A_rep_B.txt",                       4, "A_rep_B"),
    "A_and_B_both_repress": ("connectivity_matrix_A_and_B_both_repress.txt",          4, "A_rep_B_B_rep_A"),
    "A_rep_B_B_to_A":       ("connectivity_matrix_A_represses_B_B_activates_A.txt",   5, "A_rep_B_B_to_A"),
    "A_and_B":              ("connectivity_matrix_A_and_B.txt",                       0, "A_to_B_B_to_A"),
}
OUTPUT_FOLDER = {name: spec[2] for name, spec in SCENARIOS.items()}


# %% Functions
def get_base_configs(path_to_input, path_to_output, num_cores_available, n_cells=6000, burn_in=1500, twin_time=48):
    """The four configurations; `path_to_output` holds one sub-folder per configuration (OUTPUT_FOLDER).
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
            "type": name,                                               # Scenario name; the script appends _rep_<n> (it is part of the file name)
            "multiple_interaction_type": "additive",
            "number_of_parallel_parameters": 1,
            "number_of_cores_per_parameter": num_cores_available,
        })
    return configs
