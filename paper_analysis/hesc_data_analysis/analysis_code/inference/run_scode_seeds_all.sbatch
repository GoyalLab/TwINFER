#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=1-4
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -J hesc_scode_seeds_all
# Four further random starts of SCODE (all genes), seeds 10, 20, 30, 40: spread of the SCODE results between seeds. Seeds are 10 apart so that repeats never share one.
set -euo pipefail
source cluster_settings.sh
SEED=$((10 * SLURM_ARRAY_TASK_ID)) DATASET=all_genes bash run_scode.sh
