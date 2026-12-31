#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -J hesc_genie3
#SBATCH --array=0-19
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PYSCENIC_PYTHON -u run_arboreto.py genie3 --jitter 1e-5 1e-3 --part $SLURM_ARRAY_TASK_ID 20
