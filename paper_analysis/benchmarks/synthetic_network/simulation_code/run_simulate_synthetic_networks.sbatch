#!/bin/bash
# Simulate the synthetic benchmark networks, one simulation per array task (670 in total; "python3 simulate_synthetic_networks.py list" shows them).
# Usage: source env.sh; sbatch run_simulate_synthetic_networks.sbatch
# About 2 h and up to 28 GB per simulation; 40 at a time. Set the account and partition to your own.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-669%40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=45G
#SBATCH --time=04:00:00
#SBATCH --job-name=simulate_synthetic

: "${TWINFER_PROJECT_ROOT:?source env.sh first}"
: "${TWINFER_PYTHON:?source env.sh first}"
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
FOLDER="$TWINFER_CODE_ROOT/paper_analysis/benchmarks/synthetic_network/simulation_code"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_ARRAY_TASK_ID}"
cd "$FOLDER"
/usr/bin/time -v "$TWINFER_PYTHON" simulate_synthetic_networks.py "$SLURM_ARRAY_TASK_ID"
