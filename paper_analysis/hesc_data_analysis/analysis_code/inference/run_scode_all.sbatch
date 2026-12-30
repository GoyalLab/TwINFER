#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J hesc_scode_all
#SBATCH --array=0-9
# SCODE on all genes: 100 fits, 10 per task. Before: DATASET=all_genes bash run_scode.sh split.  After all tasks: DATASET=all_genes bash run_scode.sh average.
set -euo pipefail
source cluster_settings.sh
DATASET=all_genes bash run_scode.sh fit $SLURM_ARRAY_TASK_ID 10
