#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=dtt_pairs
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Mouse embryo, DNA Typewriter: tree and GEO matrices -> sister pairs and counts. Output: <REBUILD>/DTT_mouse; final_data is never written.
# Usage: sbatch run_sister_pairs_and_counts.sbatch
set -euo pipefail
ROOT=${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}
CODE=${TWINFER_CODE_ROOT:-$ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"   # conda activate does not work in batch jobs: call the environment python directly
export TWINFER_PROJECT_ROOT=$ROOT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$CODE/mouse_embryo_dna_typewriter"
$PY sister_pairs_and_counts.py
