#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=breast_cancer_cells
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Breast cancer: raw counts + lineage barcodes -> filtered counts with clone labels, for all stages together and for each stage.
# Output: <REBUILD>/breast_cancer_Watermelon and breast_cancer_Watermelon_<stage> (real_data_paths.py); final_data is never written.      Usage: sbatch run_call_clones_and_filter_cells.sbatch
set -euo pipefail
ROOT=${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}
CODE=${TWINFER_CODE_ROOT:-$ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"   # conda activate does not work in batch jobs: call the environment python directly
export TWINFER_PROJECT_ROOT=$ROOT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$CODE/breast_cancer_Watermelon"
$PY call_clones_and_filter_cells.py
