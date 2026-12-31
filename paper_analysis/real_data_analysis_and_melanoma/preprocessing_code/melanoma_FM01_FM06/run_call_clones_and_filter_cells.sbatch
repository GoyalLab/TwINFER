#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=melanoma_cells
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-1
# Melanoma: raw counts + lineage barcodes -> filtered counts with clone labels. Task 0 = treated, task 1 = untreated.
# Output: <REBUILD>/melanoma_treated_FM01 and melanoma_untreated_FM06 (real_data_paths.py); final_data is never written.      Usage: sbatch run_call_clones_and_filter_cells.sbatch
set -euo pipefail
ROOT=${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}
CODE=${TWINFER_CODE_ROOT:-$ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"   # conda activate does not work in batch jobs: call the environment python directly
export TWINFER_PROJECT_ROOT=$ROOT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$CODE/melanoma_FM01_FM06"
CONDITIONS=(treated untreated)
$PY call_clones_and_filter_cells.py ${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
