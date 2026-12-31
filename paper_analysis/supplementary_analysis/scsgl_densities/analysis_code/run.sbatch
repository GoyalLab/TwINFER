#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J scsgl_density_10reps
# SCSGL with the authors' density procedure: 74 networks x 10 replicates x 2 designs = 1,480 datasets, then scoring. Resubmit if it times out: finished datasets are skipped.
: "${TWINFER_PROJECT_ROOT:?source env.sh first}" "${TWINFER_PYTHON:?source env.sh first}" "${TWINFER_CODE_ROOT:?source env.sh first}"
LOGS="$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/scsgl_densities/analysis_data/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" 2>&1
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$TWINFER_CODE_ROOT/paper_analysis/supplementary_analysis/scsgl_densities/analysis_code"
SCSGL_ENV="$TWINFER_PROJECT_ROOT/envs/beeline/scsgl"
R_HOME="$SCSGL_ENV/lib/R" PATH="$SCSGL_ENV/bin:$PATH" "$SCSGL_ENV/bin/python" -u run_procedure.py
"$TWINFER_PYTHON" -u score.py
