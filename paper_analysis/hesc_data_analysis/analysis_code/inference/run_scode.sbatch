#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J hesc_scode
# SCODE on the upper-half heritable genes: held-out cells, 100 fits, mean of the best 50.
set -euo pipefail
source cluster_settings.sh
for step in split fit average; do bash run_scode.sh $step; done
