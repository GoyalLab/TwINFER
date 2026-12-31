#!/bin/bash
# Extended figure drift_simulation, drift scenarios: X_Y and X_to_Y, 100 replicates of 12,000 clones each, every replicate with its own
# burn-in, stored as <output_dir>/drift_<network>.tar.gz (simulate_drift_replicates.py; settings in drift_settings.json). Separate from the
# single-state / two-state simulations (run_simulate_replicates.sbatch); the two can run at the same time.
#
# Tasks    : 20 = 2 networks x 10 blocks of 10 replicates (task t = network t // 10); 2 replicates at a time with 10 numba threads each. If you
#            change n_replicates or replicates_per_task, change --array to 0-(2 x ceil(n_replicates / replicates_per_task) - 1).
# Compute  : estimated from the 6,000-clone runs (burn-in 2-4 min on 20 cores, drift 1-2.5 min on 4 threads): about 10-15 min per 12,000-clone
#            replicate on 10 threads, about 1-1.5 h per task. All 200 replicates: 200 x about 12 min x 10 threads = about 400 CPU-hours.
#            Memory about 2 GB per running replicate.
# Disk     : about 50 MB per replicate file (staging, kept) + the archives: about 12 GB in total.
# Usage    : source env.sh (repository root), edit drift_settings.json, then  sbatch run_simulate_drift_replicates.sbatch
#            A resubmitted task skips the replicates it already finished.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --job-name=drift_simulation

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/drift_simulation_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
cd "$TWINFER_CODE_ROOT/paper_analysis/extended_figures/drift_simulation/simulation_code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_drift_simulation_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_drift_replicates.py
echo "finished $(date)"
