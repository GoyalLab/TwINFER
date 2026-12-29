#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -J hesc_pairs
# Pair statistics of the ChIP edges, then the inputs of the refits.
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
$PYTHON -u tf_pairs.py
$PYTHON -u refit_inputs.py
