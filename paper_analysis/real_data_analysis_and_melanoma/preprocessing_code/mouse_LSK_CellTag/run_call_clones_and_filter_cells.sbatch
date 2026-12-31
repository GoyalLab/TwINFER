#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=celltag_cells
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# CellTag: matrices and CellTag reads -> filtered cells with clone labels. Output: <REBUILD>/mouse_LSK_CellTag; final_data is never written.
# Usage: sbatch run_call_clones_and_filter_cells.sbatch
set -euo pipefail
ROOT=${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}
CODE=${TWINFER_CODE_ROOT:-$ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code
PY="${CELLTAG_PYTHON:?export CELLTAG_PYTHON (or source env.sh) first}"   # python 3.10 with igraph < 0.10, see environment_celltag_py310.yml
export TWINFER_PROJECT_ROOT=$ROOT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$CODE/mouse_LSK_CellTag"
$PY call_clones_and_filter_cells.py
