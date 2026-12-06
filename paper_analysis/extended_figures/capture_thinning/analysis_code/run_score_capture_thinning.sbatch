#!/bin/bash
# Capture thinning / cell-level capture factor for Figures 2, 3 and 4 (score_capture_thinning.py): 12 measurement conditions x the stored
# 12,000-clone systems of each figure, scored with the final analysis code. Condition "none" must reproduce the shipped tables (checked).
# Compute  : the 2026-11-22 scoring of the three figures took about 1.5 min on 32 cores; 12 conditions about 20-30 min.
# Output   : /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/capture_thinning_20261129/
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=capture_thin
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/capture_thinning_20261129/score_%j.log
set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
# [2026-12-06 moved] cd .../paper_analysis/capture_thinning
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/extended_figures/capture_thinning/analysis_code
echo "start $(date)"
"$PY" -u score_capture_thinning.py --jobs 32
echo "done $(date)"
