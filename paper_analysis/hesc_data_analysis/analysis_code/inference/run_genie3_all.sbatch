#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J hesc_genie3_all
#SBATCH --array=0-79
# GENIE3 on all genes, targets split into 80 parts.
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PYSCENIC_PYTHON -u run_arboreto.py genie3 --dataset all_genes --part $SLURM_ARRAY_TASK_ID 80
