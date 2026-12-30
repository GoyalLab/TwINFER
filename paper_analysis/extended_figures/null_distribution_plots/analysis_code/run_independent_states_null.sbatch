#!/bin/bash
# Null-distribution extended figure: calibration of z_rho_s on a true null (independent heritable states for X and Y from the heterogeneity_vs_regulation
# X_Y_low_k_on / X_Y_high_k_on replicates, plus an optional non-inherited per-cell factor). Runs independent_states_null.py with the settings in
# independent_states_settings.json (replicates, N, cell-factor CVs, seed, output folder).
# Compute  : one sequential pass over each of two ~1 GB archives (read in parallel, 2 cores) + < 1 s per replicate and CV; < 4 GB.
# Output   : <out_dir>/independent_states_null_z_scores.csv and independent_states_null_summary.csv (out_dir from the settings).
# Usage    : source env.sh (repository root), edit independent_states_settings.json, then  sbatch run_independent_states_null.sbatch
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=indep_null
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/extended_figures/null_distribution_plots/analysis_data"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/indep_null_${SLURM_JOB_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
CODE="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
export PYTHONPATH="$CODE/package:$CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$CODE/paper_analysis/extended_figures/null_distribution_plots/analysis_code"
echo "start $(date) host $(hostname)"
"$PY" -u independent_states_null.py
echo "done $(date)"
