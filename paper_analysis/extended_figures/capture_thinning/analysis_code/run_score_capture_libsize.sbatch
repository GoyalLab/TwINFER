#!/bin/bash
# Library-size normalisation (log1p CP10k with M background UMIs) of the cell-level capture factor, Figure 2 (score_capture_libsize.py):
# 9 conditions (none + cell_cv0.3 and both_p0.5_cv0.3 x M in network-only, 200, 1000, 5000) on the stored 12,000-clone replicates.
# Compute  : about 15 min on 32 cores (the 12 conditions of score_capture_thinning.py took 14 min).
# Output   : $TWINFER_PROJECT_ROOT/final_figure_data/capture_thinning/analysis_data/
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=capture_lib
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/capture_thinning/analysis_data"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/libsize_${SLURM_JOB_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
cd "$TWINFER_CODE_ROOT/paper_analysis/extended_figures/capture_thinning/analysis_code"
echo "start $(date)"
"$PY" -u score_capture_libsize.py --jobs 32
echo "done $(date)"
