#!/bin/bash
# Launcher of simulate_cyclic_networks.py: the directed cycles of 3, 4, 5 and 6 genes (input_folder/cycle_networks/cycle_g3.txt ... cycle_g6.txt), 10 replicates of 6000 clones each.
# One array task per cycle size (task 0 = 3 genes ... task 3 = 6 genes); a task runs the 10 replicates one after the other.
# Usage (source env.sh first; sbatch passes the environment):   sbatch --array=0-3 run_simulate_cyclic_networks.sh
# Resumable: a replicate whose output file exists is skipped, so a timed-out task can be resubmitted.
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=48GB
#SBATCH --time=12:00:00
#SBATCH --job-name=cyclic_networks
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/cyclic_logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.out" 2> "$LOG.err"
fi
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
: "${TWINFER_PYTHON:?source env.sh before sbatch}"
: "${TWINFER_PROJECT_ROOT:?source env.sh before sbatch}"
SIZES=(3 4 5 6)
N="${SIZES[${SLURM_ARRAY_TASK_ID}]}"
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/paper_analysis/benchmarks/synthetic_network/simulation_code/simulate_cyclic_networks.py" \
    --input_matrix "${TWINFER_PROJECT_ROOT}/final_figure_data/benchmarks/synthetic_network/input_folder/cycle_networks/cycle_g${N}.txt" --threads "${SLURM_CPUS_PER_TASK}"
