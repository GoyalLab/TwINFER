#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J leap_scribe_48h_compare
# 48 hours against 20 h only and 1 h + 20 h, after run_48h.sbatch and the benchmark job.
: "${TWINFER_PROJECT_ROOT:?source env.sh first}" "${TWINFER_PYTHON:?source env.sh first}" "${TWINFER_CODE_ROOT:?source env.sh first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/leap_scribe_48h/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" 2>&1
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile >/dev/null 2>&1 || true
cd "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/additional_benchmark_methods/analysis_code/leap_scribe_48h"
"$TWINFER_PYTHON" -u compare_48h.py
