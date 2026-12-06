#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -J hpsc_scode
set -euo pipefail
source cluster_settings.sh
bash run_scode.sh
