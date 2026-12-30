#!/bin/bash
# Chan et al. / BEELINE dropout (q = 0, 50, 70) on the heterogeneity_vs_regulation and causal_direction_inference simulations (score_dropout.py, settings dropout_settings.json):
# 100 replicates per scenario, scored with the final figure code; q = 0 must reproduce the shipped tables (checked, the job stops otherwise).
# Compute  : reading 12 archives of 100 replicates dominates (~10-20 min); scoring a few minutes on 32 cores.
# Output   : final_figure_data/extended_figures/dropout/analysis_data/
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=dropout_f23
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/extended_figures/dropout/analysis_data"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/score_${SLURM_JOB_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
export PYTHONPATH=$TWINFER_CODE_ROOT/package:$TWINFER_CODE_ROOT:${PYTHONPATH:-}
cd "$TWINFER_CODE_ROOT/paper_analysis/extended_figures/dropout/analysis_code"
echo "start $(date)"
"$PY" -u score_dropout.py dropout_settings.json
echo "done $(date)"
