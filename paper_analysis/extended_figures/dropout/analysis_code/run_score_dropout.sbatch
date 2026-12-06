#!/bin/bash
# Chan et al. / BEELINE dropout (q = 0, 50, 70) on the Figure 2 and Figure 3 simulations (score_dropout.py, settings dropout_settings.json):
# 100 systems per scenario, scored with the final figure code; q = 0 must reproduce the shipped tables (checked, the job stops otherwise).
# Compute  : reading 12 archives of 100 systems dominates (~10-20 min); scoring a few minutes on 32 cores.
# Output   : final_figure_data/extended_figures/dropout/analysis_data/ (the run of record, job 4268798: analysis_data/dropout_20261129/)
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=dropout_f23
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/extended_figures/dropout/analysis_data/score_%j.log
set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA
export PYTHONPATH=/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package:/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER:${PYTHONPATH:-}
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/extended_figures/dropout/analysis_code
echo "start $(date)"
"$PY" -u score_dropout.py dropout_settings.json
echo "done $(date)"
