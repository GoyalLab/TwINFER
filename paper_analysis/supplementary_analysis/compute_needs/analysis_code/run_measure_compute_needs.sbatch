#!/bin/bash
# Run time and memory of the methods: one method on one data set per array task, on one core and always on the same type of node.
# "python3 measure_compute_needs.py list" shows the tasks; run "prepare" first. Tasks 0-2 and 21-23 (SCODE and GENIE3 (jitter), 36 genes) take the longest and need a partition that allows 12 h:
#     sbatch --array=0-2,21-23 --partition=<long partition> --time=12:00:00 run_measure_compute_needs.sbatch
#     sbatch --array=3-20,24-167 run_measure_compute_needs.sbatch
# Finished tasks are skipped. Set the account, partition and node type to your own.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --constraint=your_node_type
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=compute_needs
#SBATCH --output=/dev/null

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/compute_needs/analysis_data/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -eo pipefail
module load julia/1.10.2 R/4.2.3
source "${TWINFER_CODE_ROOT:?source env.sh first}/env.sh"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 JULIA_NUM_THREADS=1
"$TWINFER_PYTHON" "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/compute_needs/analysis_code/measure_compute_needs.py" run "$SLURM_ARRAY_TASK_ID"
