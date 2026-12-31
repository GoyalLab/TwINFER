#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH -t 04:00:00
#SBATCH -J grisli_all
#SBATCH --array=0-49
# GRISLI, 1 h + 20 h and 48 hours, real and synthetic: 1,480 fits, about 30 per task, 2-5 min each. Finished fits are skipped, so a stopped task can be resubmitted.
: "${TWINFER_PROJECT_ROOT:?source env.sh first}" "${TWINFER_PYTHON:?source env.sh first}" "${TWINFER_CODE_ROOT:?source env.sh first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/matlab_methods/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -eo pipefail
export OMP_NUM_THREADS=1
source /etc/profile >/dev/null 2>&1 || true; module load matlab/r2018a
cd "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/additional_benchmark_methods/analysis_code/matlab_methods"
"$TWINFER_PYTHON" -u run_matlab.py $SLURM_ARRAY_TASK_ID 50 --methods GRISLI
