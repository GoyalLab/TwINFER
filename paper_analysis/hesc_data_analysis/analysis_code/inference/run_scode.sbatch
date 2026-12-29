#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -J hesc_scode
set -euo pipefail
source cluster_settings.sh
bash run_scode.sh
