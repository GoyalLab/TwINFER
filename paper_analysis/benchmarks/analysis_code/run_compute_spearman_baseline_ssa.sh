#!/bin/bash
# Launcher: compute_spearman_baseline_ssa.py (SPEARMAN baseline on the BEELINE inputs of a tag, default ssa_or), all seven networks, 10 replicates, 2 designs = 140 runs. Submitted by submit_ssa_or_beeline.sh after the input stage.
# Manual use: sbatch run_compute_spearman_baseline_ssa.sh [--tag ssa_or]
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=02:00:00
#SBATCH --job-name=ssa_or_spearman
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
: "${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
set -euo pipefail
PROJECT=$TWINFER_PROJECT_ROOT
CODE=$PROJECT/code/TwINFER
export PYTHONPATH="$CODE/package:$CODE" TWINFER_DATA_ROOT=$PROJECT/analysis_data TWINFER_BEELINE_PATH=$PROJECT/code/Beeline
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$TWINFER_PYTHON" -u $CODE/paper_analysis/benchmarks/analysis_code/compute_spearman_baseline_ssa.py "$@"
