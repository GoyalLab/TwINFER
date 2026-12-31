#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=larry_cells
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# LARRY, after run_build_larry_matrix.sh: clone calling and cell filters.
# Input: <REBUILD>/mouse_LSK_LARRY/processed (LARRY_PROCESSED = another folder). Output: <REBUILD>/mouse_LSK_LARRY/filtered; final_data is never written.
# Usage: sbatch run_call_clones_and_filter_cells.sbatch
set -euo pipefail
ROOT=${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}
CODE=${TWINFER_CODE_ROOT:-$ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"   # conda activate does not work in batch jobs: call the environment python directly
export TWINFER_PROJECT_ROOT=$ROOT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$CODE/mouse_LSK_LARRY"
$PY call_clones_and_filter_cells.py
