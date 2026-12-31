#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -J hesc_genie3_gene
#SBATCH --array=0-335
# GENIE3 with jitter on all genes: 336 parts of 16 targets, every target saved when it is finished. Submit again to fit only the missing targets.
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PYSCENIC_PYTHON -u run_genie3_by_gene.py --part $SLURM_ARRAY_TASK_ID 336
