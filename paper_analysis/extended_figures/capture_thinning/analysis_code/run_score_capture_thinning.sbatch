#!/bin/bash
# Capture thinning / cell-level capture factor for the simulations (score_capture_thinning.py): 12 measurement conditions x the stored
# 12,000-clone replicates of each figure, scored with the final analysis code. Condition "none" must reproduce the stored tables (checked).
# Compute  : 12 conditions took 14 min on 32 cores.
# Output   : $TWINFER_PROJECT_ROOT/final_figure_data/capture_thinning/analysis_data/
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=capture_thin
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/capture_thinning/analysis_data"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/score_${SLURM_JOB_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
cd "$TWINFER_CODE_ROOT/paper_analysis/extended_figures/capture_thinning/analysis_code"
echo "start $(date)"
"$PY" -u score_capture_thinning.py --jobs 32
echo "done $(date)"
