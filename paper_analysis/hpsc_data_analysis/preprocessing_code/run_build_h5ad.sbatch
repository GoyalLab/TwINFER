#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J hpsc_build_h5ad
#SBATCH -o %x_%j.out
# Count matrix of the two-time-point hPSC endoderm dataset (build_h5ad.py). Submit from this folder:
#   TWINFER_PROJECT_ROOT=/path/to/project PYTHON=/path/to/python sbatch run_build_h5ad.sbatch
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"${PYTHON:-python}" -u build_h5ad.py
