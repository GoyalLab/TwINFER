#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -J hesc_direction
#SBATCH --array=0-19
# Direction test, one chunk per array task (direction_chunks in settings.json).
set -euo pipefail
source cluster_settings.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
$PYTHON -u direction_test.py --chunk $SLURM_ARRAY_TASK_ID
