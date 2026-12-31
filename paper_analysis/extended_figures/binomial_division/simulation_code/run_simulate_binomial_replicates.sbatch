#!/bin/bash
# Figure 2 (heterogeneity_vs_regulation), binomial division: the six single-state / two-state configurations, 100 replicates of 12,000 clones
# each, with the mother's mRNA and protein counts split binomially (p 0.5) between the sisters instead of copied. Stored as
# <output_dir>/<configuration>.tar.gz. Runs the heterogeneity_vs_regulation script paper_analysis/heterogeneity_vs_regulation/simulation_code/simulate_replicates.py
# (models in its simulation_configs.py) with the settings file binomial_settings.json next to this launcher (extended_figures/binomial_division/simulation_code/).
#
# Tasks    : 30 = 6 configurations x 5 blocks of 20 replicates; 4 replicates at a time with 10 numba threads each (5 rounds per task).
# Compute  : measured (10 threads, 2 replicates at a time) per 12,000-clone replicate: X_Y_low_k_on 1.4, X_Y 6.6, X_to_Y_low_k_on
#            7-10, X_Y_high_k_on 15, X_to_Y 15, X_to_Y_high_k_on 22-25 min; a task of 20 replicates in 5 rounds: 7 min - 2 h.
#            All 600 replicates about 1,160 CPU-hours. Memory about 2.6 GB per running replicate. Finished replicates are skipped.
# Disk     : about 34 GB (staging files kept + archives).
# Usage    : source env.sh (repository root), edit binomial_settings.json, then  sbatch run_simulate_binomial_replicates.sbatch
#            A resubmitted task skips the replicates it already finished.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --job-name=binomial_division

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/binomial_division_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
cd "$TWINFER_CODE_ROOT/paper_analysis/heterogeneity_vs_regulation/simulation_code"      # the heterogeneity_vs_regulation simulation code
SETTINGS="$TWINFER_CODE_ROOT/paper_analysis/extended_figures/binomial_division/simulation_code/binomial_settings.json"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_binomial_division_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_replicates.py "$SETTINGS"   # the script takes the settings file (full path) as its argument
echo "finished $(date)"
