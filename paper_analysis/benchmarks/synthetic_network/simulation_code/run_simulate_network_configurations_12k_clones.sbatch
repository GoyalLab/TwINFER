#!/bin/bash
# Synthetic benchmark networks with 12,000 clones: one simulation per array task (simulate_network_configurations_12k_clones.py; settings in
# simulation_settings_12k_clones.json).
#
# Tasks    : 335 with the default settings = 240 cycle_chain_autoreg (48 x 5, first, the slowest) + 5 tasks cycle of 6 genes (x 5)
#            + 15 tasks cycles of 5, 4, 3 genes (x 10, 2 simulations per task) + 75 six_gene_random (15 x 5). If you change the settings, print the list and set --array to 0-(N-1):
#                python simulate_network_configurations_12k_clones.py list
#            %40 = at most 40 tasks (40 nodes of 52 cores) at the same time.
# Compute  : about 1.6-2.4 h per simulation on 52 cores (six_gene and 6-gene cycle measured at 12k; cycle_chain_autoreg estimated),
#            about 590 node-hours in total, about 17-20 h of wall time with 40 tasks at a time. Memory: peak about 28 GB.
# Disk     : about 150 GB in total (twice the 6k files).
# Usage    : edit simulation_settings_12k_clones.json (and PY below if your python is elsewhere), make the log folder, then
#                sbatch run_simulate_network_configurations_12k_clones.sbatch
#            Nothing has to be exported or sourced. A resubmitted task skips a simulation whose output file exists.
#            One task only (e.g. a test): sbatch --array=<i> run_simulate_network_configurations_12k_clones.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --array=0-334%40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=45G
#SBATCH --time=04:00:00
#SBATCH --job-name=synth_sim12k

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_12k_clones/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/benchmarks/synthetic_network/simulation_code
export TWINFER_DATA_ROOT=$TWINFER_PROJECT_ROOT/analysis_data   # twinfer get_data_root(): the project root is its parent (input folder)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_synth12k_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
SETTINGS=simulation_settings_12k_clones.json   # settings file of the run (another file, e.g. a test, can be named here)
/usr/bin/time -v "$PY" simulate_network_configurations_12k_clones.py "$SETTINGS" "$SLURM_ARRAY_TASK_ID"     # time -v adds wall time and peak memory at the end of the log
echo "finished $(date)"
