#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 02:30:00
#SBATCH -J hesc_standins
# Stand-in genes, their Stage I pairs and the draw table (after run_pairs.sbatch).
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
$PYTHON -u standins.py
