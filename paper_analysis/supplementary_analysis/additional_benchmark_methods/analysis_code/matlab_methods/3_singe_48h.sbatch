#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 24:00:00
#SBATCH -J singe_48h
#SBATCH --array=0-39
# SINGE with all 10 replicates, 48 hours, real and synthetic: 740 fits, 18-19 per task, about 10 min to 3 h each (7-11 h per task). Finished fits are skipped.
# Optional argument: output folder (default: the output folder of settings.json, which the figures read).
: "${TWINFER_PROJECT_ROOT:?source env.sh first}" "${TWINFER_PYTHON:?source env.sh first}" "${TWINFER_CODE_ROOT:?source env.sh first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/matlab_methods/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -eo pipefail
export OMP_NUM_THREADS=1
source /etc/profile >/dev/null 2>&1 || true; module load matlab/r2018a
cd "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/additional_benchmark_methods/analysis_code/matlab_methods"
"$TWINFER_PYTHON" -u run_matlab.py $SLURM_ARRAY_TASK_ID 40 --methods SINGE ${1:+--output "$1"}
