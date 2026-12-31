#!/bin/bash
# Restart the finished benchmark simulations at the division, with binomial division (see simulate_binomial_division.py).
# Usage: source env.sh; sbatch run_simulate_binomial_division.sbatch
# 137 array tasks: 0-69 = one real network simulation each; 70-136 = ten synthetic network simulations each (670 in total).
# A finished simulation is skipped, so a stopped job can be submitted again. Set the account and partition to your own.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-136%40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --job-name=binomial_division

: "${TWINFER_PROJECT_ROOT:?source env.sh first}"
: "${TWINFER_PYTHON:?source env.sh first}"
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/logs_binomial_division"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"

TASK=$SLURM_ARRAY_TASK_ID
if [ "$TASK" -lt 70 ]; then
    SIMULATIONS=$TASK
else
    FIRST=$((70 + 10 * (TASK - 70)))
    SIMULATIONS=$(seq "$FIRST" $((FIRST + 9)))
fi
cd "$TWINFER_CODE_ROOT/paper_analysis/benchmarks/binomial_division/simulation_code"
/usr/bin/time -v "$TWINFER_PYTHON" simulate_binomial_division.py $SIMULATIONS
