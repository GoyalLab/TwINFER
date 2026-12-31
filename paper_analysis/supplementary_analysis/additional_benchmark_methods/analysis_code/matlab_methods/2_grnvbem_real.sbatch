#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH -J grnvbem_real
#SBATCH --array=0-19
# GRNVBEM, 1 h + 20 h, 7 real networks x 10 replicates: 70 fits, 3-4 per task, largest networks first (Pluripotent took 3.5 h). Finished fits are skipped, so a stopped task can be resubmitted.
: "${TWINFER_PROJECT_ROOT:?source env.sh first}" "${TWINFER_PYTHON:?source env.sh first}" "${TWINFER_CODE_ROOT:?source env.sh first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/matlab_methods/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -eo pipefail
export OMP_NUM_THREADS=1
source /etc/profile >/dev/null 2>&1 || true; module load matlab/r2018a
cd "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/additional_benchmark_methods/analysis_code/matlab_methods"
"$TWINFER_PYTHON" -u run_matlab.py $SLURM_ARRAY_TASK_ID 20 --methods GRNVBEM --only real_
