#!/bin/bash
# Two-state replicates of the drift extended figure: z_rho, z_rho_Delta, z_rho_dag and the persistence-adjusted twin cross-correlation z (z_L columns, 10,000 re-pairing shuffles) of 100 replicates per network (two_state_zL_analysis.py, settings two_state_settings.json + drift_settings.json).
# Array task 0 = X_Y (two states), 1 = X_to_Y (two states). Compute: two sequential passes over ~1.1 GB archives + ~5 s per replicate, one core, < 2 GB.
# Output   : final_figure_data/extended_figures/drift_simulation/analysis_data/z_scores_two_states_<network>.csv
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --job-name=twostate_zL
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/extended_figures/drift_simulation/analysis_data"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/twostate_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
cd "$TWINFER_CODE_ROOT/paper_analysis/extended_figures/drift_simulation/analysis_code"
echo "start $(date) task ${SLURM_ARRAY_TASK_ID}"
"$PY" -u two_state_zL_analysis.py "${SLURM_ARRAY_TASK_ID}"
echo "done $(date)"
