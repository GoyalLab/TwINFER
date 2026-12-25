#!/bin/bash
# Null-distribution extended figure: calibration of z_rho_s on a true null (independent heritable states for X and Y from the heterogeneity_vs_regulation
# A_B_low_k_on / A_B_high_k_on systems, plus an optional non-inherited per-cell factor). Runs independent_states_null.py with the settings in
# independent_states_settings.json (replicates, N, cell-factor CVs, seed, output folder).
# Compute  : one sequential pass over each of two ~1 GB archives (read in parallel, 2 cores) + < 1 s per replicate and CV; < 4 GB.
# Output   : <out_dir>/independent_states_null_z_scores.csv and independent_states_null_summary.csv (out_dir from the settings).
# Usage    : edit independent_states_settings.json (and PY below if your python is elsewhere), then  sbatch run_independent_states_null.sbatch
#            Nothing has to be exported or sourced.
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=indep_null
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/extended_figures/null_distribution_plots/analysis_data/indep_null_%j.log
set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python                     # python of an environment with the twinfer package
CODE=/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER
export PYTHONPATH="$CODE/package:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$CODE/paper_analysis/extended_figures/null_distribution_plots/analysis_code"
echo "start $(date) host $(hostname)"
"$PY" -u independent_states_null.py
echo "done $(date)"
