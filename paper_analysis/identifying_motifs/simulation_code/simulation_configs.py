"""Settings of the three triplet motifs of the identifying_motifs figure (Figure 4).

Figure  : identifying_motifs. Used by `simulate_12k_systems.py`, which runs them.
Origin  : the same settings as the three configurations of paper_analysis/triplet_motif_discrimination/simulate_1k.py (the 6,000-clone
          simulations of the figure), written out here so they can be imported; only n_cells and the output folder are parameters.
Content : `get_base_configs()` returns the three configurations (index = configuration number):
              0 fan_out            1 -> 2, 1 -> 3                     connectivity_matrix_fan_out.txt
              1 feed_forward       1 -> 2, 1 -> 3, 2 -> 3             connectivity_matrix_feed_forward.txt
              2 mutual_regulation  1 -> 2, 1 -> 3, 2 -> 3, 3 -> 2     connectivity_matrix_mutual_regulation.txt
              3 fan_in             1 -> 3, 2 -> 3                     connectivity_matrix_fan_in.txt   ([2026-11-29] not in the figure)
          Common settings: parameter row 0 of median_parameter.csv for all three genes, 6,000 h burn-in, twins simulated for 48 h after
          division and sampled hourly, additive model for genes with several regulators.
Inputs  : the connectivity matrices and median_parameter.csv in `path_to_input` (final_figure_data/identifying_motifs/input_folder/).
Usage   : from simulation_configs import get_base_configs
          configs = get_base_configs(path_to_input, path_to_output, num_cores_available, n_cells=12000)
"""

MOTIFS = [                                      # (name = archive name of the analysis, connectivity matrix, type string of simulate_1k.py)
    ("fan_out", "connectivity_matrix_fan_out.txt", "Fan_out"),
    ("feed_forward", "connectivity_matrix_feed_forward.txt", "Feed_forward"),
    ("mutual_regulation", "connectivity_matrix_mutual_regulation.txt", "Mutual_regulation"),
    # [2026-11-29] fan-in (1 -> 3, 2 -> 3): not in the figure; same model as the other three (row 0, 6,000 h burn-in, additive)
    ("fan_in", "connectivity_matrix_fan_in.txt", "Fan_in"),
]


def get_base_configs(path_to_input, path_to_output, num_cores_available, n_cells=6000):
    """The three configurations; `path_to_output` is the folder that will hold the simulation files."""
    return [
        {
            "n_cells": n_cells,                                           # Number of cells before division (number of twin pairs)
            "simulation_time_before_division": 6000,                      # Burn-in before division, long enough to reach steady state [hours]
            "twin_simulation_time_after_division": 48,                    # Twins are simulated this long after division [hours]
            "twin_measurement_resolution": 1,                             # Time between two measurements of the twins [hours]
            "path_to_connectivity_matrix": f"{path_to_input}/{matrix}",   # GRN to simulate
            "param_csv": f"{path_to_input}/median_parameter.csv",         # Parameters of all genes and interaction terms
            "rows_to_use": [[0] * 3],                                     # Row of median_parameter.csv for genes 1, 2 and 3
            "output_folder": f"{path_to_output}",                         # Output folder
            "log_file": f"{path_to_output}/figure_4.log",                 # Log file
            "log_pi_on": False,
            "type": name,                                                 # Motif name (part of the file name)
            "type_simulate_1k": type_1k,                                  # The type string of simulate_1k.py (documentation only)
            "multiple_interaction_type": "additive",
            "number_of_parallel_parameters": 1,                           # Parameter sets run in parallel
            "number_of_cores_per_parameter": num_cores_available,         # numba threads per simulation
        }
        for name, matrix, type_1k in MOTIFS
    ]
