#!/bin/bash
# Figure 2 (heterogeneity_vs_regulation): all single-state / two-state simulations of the figure, 6 configurations x 100 replicates of 12,000
# clones, stored as <output_dir>/<configuration>.tar.gz (simulate_replicates.py; settings in simulation_settings.json, models in
# simulation_configs.py). The drift scenarios have their own launcher (paper_analysis/extended_figures/drift_simulation/simulation_code/run_simulate_drift_replicates.sbatch).
#
# Tasks    : 60 = 6 configurations x 10 blocks of 10 replicates (task t = configuration t // 10, replicates 10 (t % 10) .. +9); 2 replicates at a time
#            with 10 numba threads each. If you change n_replicates or replicates_per_task in the settings, change --array to
#            0-(6 x ceil(n_replicates / replicates_per_task) - 1). The task that finishes a configuration's last replicate packs its archive.
# Compute  : measured at 6,000 clones on 20 cores: 0.5-7.4 min per replicate (medians X_Y_low_k_on 0.6, X_Y 2.0, X_to_Y_low_k_on 2.6,
#            X_Y_high_k_on 3.5, X_to_Y 3.9, X_to_Y_high_k_on 6.0 min). 12,000 clones is twice the cells, so about twice that, and about
#            twice again on 10 threads: up to about 30 min per replicate, at most about 2.5 h per task of 10 replicates (5 rounds of 2).
#            All 600 replicates: about 1,250 CPU-hours. Memory about 2.6 GB per running replicate.
# Disk     : about 46 MB per replicate file (staging, kept) + about 11 MB per replicate in the archive: about 34 GB in total.
# Usage    : source env.sh (repository root), edit simulation_settings.json, then  sbatch run_simulate_replicates.sbatch
#            A resubmitted task skips the replicates it already finished.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-59
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --job-name=simulate_heterogeneity_vs_regulation

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/simulate_heterogeneity_vs_regulation_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
# the repository: TWINFER_CODE_ROOT (set by env.sh), otherwise code/TwINFER in the project folder
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # also used in simulation_settings.json
cd "$TWINFER_CODE_ROOT/paper_analysis/heterogeneity_vs_regulation/simulation_code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_heterogeneity_vs_regulation_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_replicates.py
echo "finished $(date)"
