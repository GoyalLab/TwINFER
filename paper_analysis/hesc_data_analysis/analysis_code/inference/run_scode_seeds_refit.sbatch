#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=1-4
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -J hesc_scode_seeds_refit
# Four further random starts of SCODE (upper-half heritable genes), seeds 10, 20, 30, 40: spread of the SCODE results between seeds. Seeds are 10 apart so that repeats never share one.
set -euo pipefail
source cluster_settings.sh
SEED=$((10 * SLURM_ARRAY_TASK_ID)) DATASET=refit bash run_scode.sh
