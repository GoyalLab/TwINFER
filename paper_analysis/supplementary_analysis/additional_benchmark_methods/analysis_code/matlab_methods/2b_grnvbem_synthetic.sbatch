#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH -J grnvbem_synthetic
#SBATCH --array=0-39
# GRNVBEM, 1 h + 20 h, 67 synthetic networks (3-10 genes) x 10 replicates: 670 fits, 16-17 per task, about 12-20 min each. Finished fits are skipped, so a stopped task can be resubmitted.
: "${TWINFER_PROJECT_ROOT:?source env.sh first}" "${TWINFER_PYTHON:?source env.sh first}" "${TWINFER_CODE_ROOT:?source env.sh first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/matlab_methods/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -eo pipefail
export OMP_NUM_THREADS=1
source /etc/profile >/dev/null 2>&1 || true; module load matlab/r2018a
cd "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/additional_benchmark_methods/analysis_code/matlab_methods"
"$TWINFER_PYTHON" -u run_matlab.py $SLURM_ARRAY_TASK_ID 40 --methods GRNVBEM --only synthetic_
