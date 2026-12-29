#!/usr/bin/env python3
"""Simulate the 14-gene network of Figure 1 (connectivity_matrix_figure_1_network.txt): 10 replicates of 12,000 clones.

Figure   : figure_1_network (simulation only).
Network  : 1 -> 2, 1 -> 3, 2 -> 4;  5 -> 6, 5 -> 7, 6 -> 7, 6 -> 8;  10 -> 11, 11 -> 12, 12 -> 13, 12 -> 14, 13 <-> 14 (all activations; genes 9 is isolated).
Model    : the identifying_motifs model (simulation_configs.py of identifying_motifs): parameter row 0 of median_parameter.csv for every gene, 6,000 h burn-in,
           twins for 48 h after division sampled hourly, additive model. The activation constants K are the fixed values
           below, not the K of the parameter file.
Settings : simulation_settings.json (this folder): replicates, clones, burn-in, threads, input and output folders.
Run      : sbatch run_simulate_figure_1_network_12k.sbatch (one replicate per array task); by hand: python simulate_figure_1_network_12k.py [settings.json] <replicate>.
Output   : <output_dir>/replicate_<k>/df_rows_..._ncells_12000_figure_1_network_rep<k>_<id>.csv; a finished replicate is skipped when the task is resubmitted.
Requires : the twinfer package, numba, numpy, pandas."""
import glob, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARGS = sys.argv[1:]
sys.path.append(str(HERE.parents[1]))                    # paper_analysis/simulate_and_compress.py
from simulate_and_compress import read_settings
SETTINGS = read_settings(next((a for a in ARGS if a.endswith(".json")), HERE / "simulation_settings.json"), ["connectivity_matrix", "param_csv", "output_dir"])
numbers = [a for a in ARGS if not a.endswith(".json")]
REPLICATE = int(numbers[0]) if numbers else int(os.environ["SLURM_ARRAY_TASK_ID"])
assert 0 <= REPLICATE < SETTINGS["n_replicates"], f"replicate {REPLICATE} outside 0..{SETTINGS['n_replicates'] - 1}"
sys.path.insert(0, str(HERE.parents[2] / "package"))
from numba import set_num_threads
set_num_threads(int(SETTINGS["cores"]))
from twinfer.simulation.gillespie_simulations import process_param_set

# K (protein numbers at half activation); K[i, j] = regulator i -> target j
P1, P2_FFL, P2_CASCADE, P3_CASCADE, MUTUAL = 29965.104, 119763.6917, 119763.6917, 122672.08966666667, 183129.91801931517
K = np.zeros((14, 14))
K[0, 1] = K[0, 2] = P1                                   # 1 -> 2, 1 -> 3
K[1, 3] = P2_CASCADE                                     # 2 -> 4
K[4, 5] = K[4, 6] = P1                                   # 5 -> 6, 5 -> 7
K[5, 6] = K[5, 7] = P2_FFL                               # 6 -> 7, 6 -> 8
K[9, 10] = P1                                            # 10 -> 11
K[10, 11] = P2_CASCADE                                   # 11 -> 12
K[11, 12] = K[11, 13] = P3_CASCADE                       # 12 -> 13, 12 -> 14
K[12, 13] = K[13, 12] = MUTUAL                           # 13 <-> 14
connectivity = np.loadtxt(SETTINGS["connectivity_matrix"], delimiter=",")
assert connectivity.shape == (14, 14) and ((K > 0) == (connectivity != 0)).all(), "K matrix does not match the connectivity matrix"

out = Path(SETTINGS["output_dir"]) / f"replicate_{REPLICATE}"
out.mkdir(parents=True, exist_ok=True)
if glob.glob(str(out / "df_rows_*.csv")):
    print(f"replicate {REPLICATE} already finished: {glob.glob(str(out / 'df_rows_*.csv'))[0]}"); sys.exit(0)
config = {"n_cells": int(SETTINGS["n_cells"]), "simulation_time_before_division": int(SETTINGS["burn_in_hours"]),
          "twin_simulation_time_after_division": int(SETTINGS["twin_hours"]), "twin_measurement_resolution": int(SETTINGS["measurement_hours"]),
          "path_to_connectivity_matrix": SETTINGS["connectivity_matrix"], "param_csv": SETTINGS["param_csv"], "output_folder": str(out),
          "log_file": str(out / "figure_1_network.log"), "log_pi_on": False, "type": f"figure_1_network_rep{REPLICATE}", "use_given_K": True, "K_to_use": K,
          "multiple_interaction_type": "additive", "combinatorial_interaction_type": "additive", "number_of_parallel_parameters": 1,
          "number_of_cores_per_parameter": int(SETTINGS["cores"]), "save_before_division": False}
rows = [0] * 14
path = process_param_set(rows, "rows_" + "_".join(map(str, rows)), config)
print("finished replicate", REPLICATE, path)
