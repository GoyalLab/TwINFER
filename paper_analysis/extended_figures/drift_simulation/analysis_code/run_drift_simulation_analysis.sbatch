#!/bin/bash
# Drift simulation (k_on ramp) extended figure: trajectories of system 0 and the z-scores (z_rho, z_rho_Delta, z_dag, hPSC z_L with
# 10,000 re-pairing shuffles) of the 100 drift systems per network (drift_simulation_analysis.py, settings drift_settings.json).
# Array task 0 = drift_A_B, 1 = drift_A_to_B. Compute: one sequential pass over a ~1.1 GB archive + ~5 s per system, one core, < 2 GB.
# Output   : final_figure_data/extended_figures/drift_simulation/analysis_data/{trajectory,z_scores}_<network>.csv
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --job-name=drift_zL
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/extended_figures/drift_simulation/analysis_data/drift_%A_%a.log
set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/extended_figures/drift_simulation/analysis_code
echo "start $(date) task ${SLURM_ARRAY_TASK_ID}"
"$PY" -u drift_simulation_analysis.py "${SLURM_ARRAY_TASK_ID}"
echo "done $(date)"
