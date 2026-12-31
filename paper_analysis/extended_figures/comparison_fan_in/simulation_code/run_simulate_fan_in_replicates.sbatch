#!/bin/bash
# Fan-in motif (1 -> 3, 2 -> 3; not in identifying_motifs): 100 replicates of 12,000 clones with the model of the figure motifs, stored as
# <output_dir>/fan_in.tar.gz (identifying_motifs/simulation_code/simulate_replicates.py with the fan_in_settings.json next to this file; model in simulation_configs.py).
#
# Tasks    : 34 blocks of 3 replicates (the last has 1); the 3 replicates of a task run at the same time with 16 numba threads each.
# Compute  : as the identifying_motifs motifs: about 2.2 h per 12,000-clone replicate on 12 threads (6,000 h burn-in), about 2-2.5 h per task;
#            100 replicates: about 2,700 CPU-hours. Memory: 46 GB peak with 3 replicates at once.
# Disk     : about 62 MB per replicate file (staging, kept) + the archive: about 8 GB.
# Usage    : source env.sh (repository root), edit fan_in_settings.json, then  sbatch run_simulate_fan_in_replicates.sbatch
#            A resubmitted task skips the replicates it already finished.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-33
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=fan_in_simulation

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/fan_in_simulation_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
SETTINGS="$TWINFER_CODE_ROOT/paper_analysis/extended_figures/comparison_fan_in/simulation_code/fan_in_settings.json"   # absolute path: the identifying_motifs simulator reads it from here
cd "$TWINFER_CODE_ROOT/paper_analysis/identifying_motifs/simulation_code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_fan_in_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_replicates.py "$SETTINGS"
echo "finished $(date)"
