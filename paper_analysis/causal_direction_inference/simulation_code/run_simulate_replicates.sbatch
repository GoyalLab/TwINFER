#!/bin/bash
# Figure 2 (causal_direction_inference): the four scenarios simulated for this figure, 100 replicates of 12,000 clones each, stored as
# <output_dir>/<scenario>.tar.gz (simulate_replicates.py; settings in simulation_settings.json, models in simulation_configs.py).
# X_Y and X_to_Y come from the heterogeneity_vs_regulation run (heterogeneity_vs_regulation/simulation_code/run_simulate_replicates.sbatch); each task links
# their archives into output_dir once they exist.
#
# Tasks    : 40 = 4 scenarios x 10 blocks of 10 replicates (task t = scenario t // 10, replicates 10 (t % 10) .. +9); 2 replicates at a time with
#            10 numba threads each. If you change n_replicates or replicates_per_task, change --array to 0-(4 x ceil(n_replicates / replicates_per_task) - 1).
# Compute  : measured at 6,000 clones: about 130 s per replicate on 20 cores (1,900 s on 1). 12,000 clones on 10 threads: about 9 min per
#            replicate, about 45 min per task of 10 replicates. All 400 replicates: 400 x 9 min x 10 threads = about 600 CPU-hours.
#            Memory about 4 GB per running replicate.
# Disk     : about 46 MB per replicate file (staging, kept) + the archives: about 23 GB in total.
# Usage    : source env.sh (repository root), edit simulation_settings.json, then  sbatch run_simulate_replicates.sbatch
#            A resubmitted task skips the replicates it already finished.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-39
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --job-name=simulate_causal_direction_inference

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/simulate_causal_direction_inference_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
# the repository: TWINFER_CODE_ROOT (set by env.sh), otherwise code/TwINFER in the project folder
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # also used in simulation_settings.json
cd "$TWINFER_CODE_ROOT/paper_analysis/causal_direction_inference/simulation_code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_causal_direction_inference_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_replicates.py
echo "finished $(date)"
