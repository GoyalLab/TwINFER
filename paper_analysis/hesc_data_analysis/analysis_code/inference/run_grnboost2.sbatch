#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -J hesc_grnboost2
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PYSCENIC_PYTHON -u run_arboreto.py grnboost2
