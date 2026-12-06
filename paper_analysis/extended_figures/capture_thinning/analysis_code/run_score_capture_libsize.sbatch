#!/bin/bash
# Library-size normalisation (log1p CP10k with M background UMIs) of the cell-level capture factor, Figures 2, 3, 4 (score_capture_libsize.py):
# 9 conditions (none + cell_cv0.3 and both_p0.5_cv0.3 x M in network-only, 200, 1000, 5000) on the stored 12,000-clone systems.
# Compute  : the 2026-11-22 scoring of the three figures took about 1.5 min on 32 cores; 9 conditions: the 12-condition run (4252417) took 14 min.
# Output   : /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/capture_thinning_20261129/
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=capture_lib
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/capture_thinning_20261129/libsize_%j.log
set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
# [2026-12-06 moved] cd .../paper_analysis/capture_thinning
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/extended_figures/capture_thinning/analysis_code
echo "start $(date)"
"$PY" -u score_capture_libsize.py --jobs 32
echo "done $(date)"
