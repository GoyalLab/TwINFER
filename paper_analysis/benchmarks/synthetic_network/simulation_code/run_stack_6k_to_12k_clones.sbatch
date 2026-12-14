#!/bin/bash
# Stacked 12,000-clone systems (replicates 5-9 of the 12k set) from pairs of 6,000-clone simulations (stack_6k_to_12k_clones.py; settings in
# stacking_settings_12k_clones.json). 320 systems (240 cycle_chain_autoreg, 75 six_gene_random, 5 cyclic_g6) over 4 tasks of 1 core (2026-12-02: was 16).
# Compute  : measured 11 s per system (10-gene network, one core): about 80 systems and 15 min per task (16 tasks: 20 systems, 4 min).
# Memory   : measured peak 2.5 GB per task (two 6k tables + the stacked one). Disk: about 50 GB in total.
# Usage    : edit stacking_settings_12k_clones.json (and PY below if your python is elsewhere), then
#                sbatch run_stack_6k_to_12k_clones.sbatch            (--array must be 0-(n_tasks - 1))
#            Nothing has to be exported or sourced. Resumable: a system whose output file exists is skipped.
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --job-name=stack12k

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_12k_clones/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with pandas (and the twinfer package for the network list)
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/benchmarks/synthetic_network/simulation_code
export TWINFER_DATA_ROOT=$TWINFER_PROJECT_ROOT/analysis_data
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
SETTINGS=stacking_settings_12k_clones.json
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
/usr/bin/time -v "$PY" stack_6k_to_12k_clones.py "$SETTINGS" "$SLURM_ARRAY_TASK_ID"
echo "finished $(date)"
