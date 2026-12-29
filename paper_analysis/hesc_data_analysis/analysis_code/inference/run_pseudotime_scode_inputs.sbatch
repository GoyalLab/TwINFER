#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -J hesc_pseudotime
# Diffusion pseudotime, then the SCODE input of the all-gene fit (needs all_gene_inputs.py to have been run).
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
$PYTHON -u pseudotime.py
$PYTHON -u all_gene_inputs.py --scode
