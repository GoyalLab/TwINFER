#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J hesc_gb2_all
#SBATCH --array=0-3
# GRNBoost2 on all genes, targets split into 4 parts (about 1.5 hours each).  After all tasks: run_arboreto.py grnboost2 --dataset all_genes --combine 4.
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PYSCENIC_PYTHON -u run_arboreto.py grnboost2 --dataset all_genes --part $SLURM_ARRAY_TASK_ID 4
