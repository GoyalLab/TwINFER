#!/bin/bash
#SBATCH -A p32655
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -J hpsc_gb2_all
# GRNBoost2 on all genes.
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PYSCENIC_PYTHON -u run_arboreto.py grnboost2 --dataset all_genes
