from twinfer.utils.paths import get_data_root as _twinfer_get_data_root
TWINFER_PROJECT_ROOT = _twinfer_get_data_root().parent  # [2026-09-30 added: replaces hardcoded project-root paths (/home/gzu5140/TwINFER_KA, /gpfs/projects/b1255/hzhang/TwINFER_KA, old Keerthana_b1042 tree)]
# All packages needed to run TwINFER simulation and inference are listed here.
# If any of them are not installed, please install them using pip or conda env.
# %%
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numba
import tqdm
import scipy
import seaborn
import os
import sys
import argparse
from numba import set_num_threads, get_num_threads
#%%
path_to_code_repo = f'{TWINFER_PROJECT_ROOT}/code/TwINFER'
# [2026-10-01 commented out: /scratch/gzu5140 is purged scratch; see REPOINT_LOG.tsv] path_to_output = "/scratch/gzu5140/motif_1k/"
path_to_output = f"{TWINFER_PROJECT_ROOT}/simulation_data/figure_4/1k_per_motif/"

#%%

# ==========================================================
# Parse SLURM array index (0–4)
# ==========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--config_index", type=int, default=0)
parser.add_argument("--n_reps", type=int, default=10)
parser.add_argument("--rep_offset", type=int, default=0)
parser.add_argument("--cores", type=int, default=8)
# [2026-10-01 added] options used by the multi-core launcher run_1k_per_motif_multicore.py
parser.add_argument("--output_folder", type=str, default=None)
parser.add_argument("--burnin_hours", type=int, default=None)
parser.add_argument("--save_before_division", type=int, default=1)
parser.add_argument("--param_csv", type=str, default=None)   # [2026-10-04 added] parameter table override (default: median_parameter.csv)
args, _ = parser.parse_known_args()
config_index = args.config_index
print(f"🔧 Running base_config #{config_index}")
# ==========================================================
# Define base configurations (5 configs: indices 0..4)
# ==========================================================
protein_1 = 29965.104
protein_2 = 119763.6917

K_matrix = [[0, protein_1, protein_1], [0,0, protein_2], [0,0,0]]
# K_matrix = [[0, protein_1, 0,0,0], [0,0, protein_2,0,0], [0,0,0, protein_3,0], [0,0,0,0,protein_4], [0,0,0,0,0]]
base_configs = [
    {
        'n_cells': 6000, #Number of cells before division (number of twin pairs)
        'simulation_time_before_division': 6000, #The time used to run the initial cells before division. User must set this time to ensure the population reaches steady state [hours]
        'twin_simulation_time_after_division': 48, #The time twin cells are simulated after division and measurements are stored in the output[hours]
        'twin_measurement_resolution': 1, #The time between each measurement of twin cells [hours]. For example, if twin_sampling_duration is 12 and twin_measurement_resolution is 1, the final dataframe will contain hourly measurements for 12 hours (0 is birth).
        "path_to_connectivity_matrix": f"{path_to_code_repo}/simulation_example_input_data/connectivity_matrix_fan_out.txt", #path to the connectivity matrix specifying the GRN to simulate
        "param_csv": f"{path_to_code_repo}/simulation_example_input_data/median_parameter.csv", #Path to the parameters for all genes and interaction terms
        "rows_to_use": [[0]*3], #Rows in the parameter's csv file for each gene. Example - [0,0] will mean use row 0 parameters for both gene 1 and 2. The length should be equal to number of genes in the system. Ensure that each row in the parameter.csv has unique index.
        "output_folder": f"{path_to_output}", #Path to the output folder
        "log_file": f"{path_to_output}/figure_4.log",  # Name of the network used -- will be in the filename
        "log_pi_on": False,
        "type": "Fan_out",  # Name of the network used -- will be in the filename
        "multiple_interaction_type": "additive",
        "number_of_parallel_parameters": 1, #Number of parameters to be run in parallel
        "number_of_cores_per_parameter": args.cores, #Number of cores to be used per parameter (number_of_parallel_parameters * number_of_cores_per_parameter = number of cores in your computer)
    },
    {
        'n_cells': 6000, #Number of cells before division (number of twin pairs)
        'simulation_time_before_division': 6000, #The time used to run the initial cells before division. User must set this time to ensure the population reaches steady state [hours]
        'twin_simulation_time_after_division': 48, #The time twin cells are simulated after division and measurements are stored in the output[hours]
        'twin_measurement_resolution': 1, #The time between each measurement of twin cells [hours]. For example, if twin_sampling_duration is 12 and twin_measurement_resolution is 1, the final dataframe will contain hourly measurements for 12 hours (0 is birth).
        "path_to_connectivity_matrix": f"{path_to_code_repo}/simulation_example_input_data/connectivity_matrix_feed_forward.txt", #path to the connectivity matrix specifying the GRN to simulate
        "param_csv": f"{path_to_code_repo}/simulation_example_input_data/median_parameter.csv", #Path to the parameters for all genes and interaction terms
        "rows_to_use": [[0]*3], #Rows in the parameter's csv file for each gene. Example - [0,0] will mean use row 0 parameters for both gene 1 and 2. The length should be equal to number of genes in the system. Ensure that each row in the parameter.csv has unique index.
        "output_folder": f"{path_to_output}", #Path to the output folder
        "log_file": f"{path_to_output}/figure_4.log",  # Name of the network used -- will be in the filename
        "log_pi_on": False,
        "multiple_interaction_type": "additive",
        "type": "Feed_forward",  # Name of the network used -- will be in the filename
        "number_of_parallel_parameters": 1, #Number of parameters to be run in parallel
        "number_of_cores_per_parameter": args.cores, #Number of cores to be used per parameter (number_of_parallel_parameters * number_of_cores_per_parameter = number of cores in your computer)
    },
    {
        'n_cells': 6000, #Number of cells before division (number of twin pairs)
        'simulation_time_before_division': 6000, #The time used to run the initial cells before division. User must set this time to ensure the population reaches steady state [hours]
        'twin_simulation_time_after_division': 48, #The time twin cells are simulated after division and measurements are stored in the output[hours]
        'twin_measurement_resolution': 1, #The time between each measurement of twin cells [hours]. For example, if twin_sampling_duration is 12 and twin_measurement_resolution is 1, the final dataframe will contain hourly measurements for 12 hours (0 is birth).
        "path_to_connectivity_matrix": f"{path_to_code_repo}/simulation_example_input_data/connectivity_matrix_mutual_regulation.txt", #path to the connectivity matrix specifying the GRN to simulate
        "param_csv": f"{path_to_code_repo}/simulation_example_input_data/median_parameter.csv", #Path to the parameters for all genes and interaction terms
        "rows_to_use": [[0]*3], #Rows in the parameter's csv file for each gene. Example - [0,0] will mean use row 0 parameters for both gene 1 and 2. The length should be equal to number of genes in the system. Ensure that each row in the parameter.csv has unique index.
        "output_folder": f"{path_to_output}", #Path to the output folder
        "log_file": f"{path_to_output}/figure_4.log",  # Name of the network used -- will be in the filename
        "log_pi_on": False,
        "multiple_interaction_type": "additive",
        "type": "Mutual_regulation",  # Name of the network used -- will be in the filename
        "number_of_parallel_parameters": 1, #Number of parameters to be run in parallel
        "number_of_cores_per_parameter": args.cores, #Number of cores to be used per parameter (number_of_parallel_parameters * number_of_cores_per_parameter = number of cores in your computer)
    }
]
# ==========================================================
# Select config by array index (with sanity check)
# ==========================================================
if not (0 <= config_index < len(base_configs)):
    raise ValueError(
        f"config_index={config_index} is out of range for {len(base_configs)} configs. "
        f"Set your SLURM array to 0–{len(base_configs) - 1}."
    )
base_config = base_configs[config_index]
# [2026-10-01 added] overrides (defaults keep the old behaviour)
if args.output_folder: base_config["output_folder"] = args.output_folder; base_config["log_file"] = f"{args.output_folder}/figure_4.log"
if args.burnin_hours: base_config["simulation_time_before_division"] = args.burnin_hours
# base_config["save_before_division"] = bool(args.save_before_division)   # [2026-10-31 replaced: 2 = only if the steady-state check failed]
base_config["save_before_division"] = {0: False, 1: True, 2: "if_not_steady"}[args.save_before_division]
if args.param_csv: base_config["param_csv"] = args.param_csv
# Configure numba threads
set_num_threads(base_config["number_of_cores_per_parameter"])
print(f"🧠 Using {get_num_threads()} threads for config: {base_config['type']}")
# ==========================================================
# Import TwINFER gillespie script from local repo
# ==========================================================
import importlib
import sys
import os

# Make sure this path is on sys.path so Python can find the package
if path_to_code_repo not in sys.path:
    pass
    # [2026-09-30 commented out: modules are imported via dotted package paths (env.sh puts clean_code and clean_code/package on PYTHONPATH)]
    # sys.path.insert(0, path_to_code_repo)
# Now imports will be resolved relative to that repo
from twinfer.simulation.gillespie_simulations import process_param_set



# Ensure output directory exists
os.makedirs(base_config['output_folder'], exist_ok=True)
# Prepare rows and labels
rows_to_use = base_config['rows_to_use']   # e.g. [[7,7,7]]
labels = ["rows_" + "_".join(map(str, row)) for row in rows_to_use]
original_type = base_config["type"]
last_path = None
# ==========================================================
# Run 10 replicates of this config
# ==========================================================
for i in range(args.rep_offset, args.rep_offset + args.n_reps):
    # shallow copy so we don't mutate base_config
    cfg = dict(base_config)
    cfg["type"] = f"{original_type}_{config_index}_{i}"
    print(f"▶️  Running replicate {i} with type={cfg['type']}")
    path_to_simulation_file = process_param_set(
        rows_to_use[0],
        labels[0],
        cfg
    )
    last_path = path_to_simulation_file
print(f"✅ Last simulation file saved as: {last_path}")
