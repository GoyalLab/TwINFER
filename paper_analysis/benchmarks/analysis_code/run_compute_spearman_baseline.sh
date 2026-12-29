#!/bin/bash
# Co-expression baseline of the real networks as a SLURM job: seven networks, two designs, 10 replicates.
# Example : source env.sh; sbatch run_compute_spearman_baseline.sh
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=02:00:00
#SBATCH --job-name=spearman_baseline
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
: "${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
set -euo pipefail
PROJECT=$TWINFER_PROJECT_ROOT
CODE="${TWINFER_CODE_ROOT:-$PROJECT/code/TwINFER}"        # the repository (set by env.sh)
export PYTHONPATH="$CODE/package:$CODE" TWINFER_DATA_ROOT=$PROJECT/analysis_data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$TWINFER_PYTHON" -u $CODE/paper_analysis/benchmarks/analysis_code/compute_spearman_baseline.py --set real "$@"
