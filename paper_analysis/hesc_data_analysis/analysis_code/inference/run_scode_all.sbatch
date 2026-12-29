#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -J hesc_scode_all
# SCODE on all genes.
set -euo pipefail
source cluster_settings.sh
DATASET=all_genes bash run_scode.sh
