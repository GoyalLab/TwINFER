#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=50
#SBATCH --mem=20GB
#SBATCH --time=48:00:00
#SBATCH --job-name=scan_A_and_B
#SBATCH --array=0-41

# Parameter-scan simulations, topology A_and_B (gene_1 <-> gene_2 both directions, matrix 0,1;1,0).
#
# Figure     : parameter_scan (used by heterogeneity_vs_regulation and causal_direction_inference).
# What it does: simulates 25,000 parameter sets (Latin hypercube, parameter_generation_for_simulation.ipynb) of the 2-gene system A_and_B:
#                6,000 cells, 2000 h burn-in, twins for 48 h after division, sampled hourly. One output file per parameter set.
#                Parameters come from parameters_3genes_repression_reg_pi_on_r_add_scaled.csv; the network from connectivity_matrix_A_and_B.txt (sheet: input_folder, network: simulation_example_input_data of the repository).
# Array tasks : task k simulates parameter sets 600k ... 600k+599 (set 24,999 is the last), so --array=0-41 covers all 25,000 sets.
#                Sets whose output file already exists are skipped, so a stopped array can simply be resubmitted.
# Environment : OUT_ROOT           output root (default final_figure_data/parameter_scan/simulation_data/parameter_scan_raw);
#                                  files go to $OUT_ROOT/A_and_B/ and logs to $OUT_ROOT/logs/
#               SAVE_BEFORE_DIVISION=1  also write the large simulation_before_division_* file (default: not written)
#               SET_LIST_FILE      a text file with one parameter-set id per line; then array task k simulates only the id on line k+1
#                                  (use it to re-simulate chosen sets, e.g.  SET_LIST_FILE=ids.txt sbatch --array=0-13 run_gillespie_A_and_B.sh)
# Usage       : source code/TwINFER/env.sh          # sets TWINFER_PROJECT_ROOT, TWINFER_PYTHON
#               sbatch run_gillespie_A_and_B.sh
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/parameter_scan_A_and_B_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.out" 2> "$LOG.err"
fi
set -euo pipefail
: "${TWINFER_PROJECT_ROOT:?source code/TwINFER/env.sh before submitting}"
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"

DATA="$TWINFER_PROJECT_ROOT/final_figure_data/parameter_scan"
INPUT="$DATA/input_folder"                                                                         # parameter sheets
MATRICES="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}/simulation_example_input_data"       # connectivity matrices (in the repository)
OUT_ROOT="${OUT_ROOT:-$DATA/simulation_data/parameter_scan_raw}"
OUT="$OUT_ROOT/A_and_B"
mkdir -p "$OUT" "$OUT_ROOT/logs"

N_SETS=25000
CHUNK=600
if [ -n "${SET_LIST_FILE:-}" ]; then
    first=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SET_LIST_FILE")
    last=$first
    [ -n "$first" ] || { echo "no id on line $((SLURM_ARRAY_TASK_ID + 1)) of $SET_LIST_FILE"; exit 0; }
else
    first=$((CHUNK * SLURM_ARRAY_TASK_ID))
    last=$((first + CHUNK - 1))
    [ "$last" -lt "$N_SETS" ] || last=$((N_SETS - 1))
fi
# row_to_start / row_to_end are parameter-set ids and both are INCLUSIVE
extra=""
[ "${SAVE_BEFORE_DIVISION:-0}" = "1" ] || extra="--no_save_before_division"

echo "A_and_B: parameter sets $first-$last -> $OUT  ($(date))"
"$PY" -m twinfer.simulation.gillespie_simulations \
    --path_to_connectivity_matrix "$MATRICES/connectivity_matrix_A_and_B.txt" \
    --param_csv "$INPUT/parameters_3genes_repression_reg_pi_on_r_add_scaled.csv" \
    --row_to_start "$first" \
    --row_to_end "$last" \
    --output_folder "$OUT" \
    --log_file "$OUT_ROOT/logs/A_and_B.jsonl" \
    --type "A_and_B" \
    --number_parallel_processes 2 \
    --number_of_cores_per_parameter 24 \
    --n_genes 2 \
    --n_cells 6000 \
    --simulation_time_before_division 2000 \
    --twin_simulation_time_after_division 48 \
    --twin_measurement_resolution 1 \
    $extra
echo "A_and_B: done  ($(date))"
