#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -J hesc_pca_pseudotime
# PCA of all cells (pca_50.npz) and diffusion pseudotime of the cells with a clone label (pseudotime.csv).
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
$PYTHON -u pseudotime.py
