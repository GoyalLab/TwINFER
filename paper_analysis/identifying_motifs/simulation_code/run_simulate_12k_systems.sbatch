#!/bin/bash
# Figure 2 (identifying_motifs): all simulations of the figure, 3 motifs x 100 systems of 12,000 clones, stored as <output_dir>/<motif>.tar.gz
# (simulate_12k_systems.py; settings in simulation_settings.json, models in simulation_configs.py).
#
# Tasks    : 102 = 3 motifs x 34 blocks of 3 systems (the last block of each motif has 1); task t = motif t // 34. The 3 systems of a task run
#            at the same time with 16 numba threads each. If you change n_systems or systems_per_task, change --array to
#            0-(3 x ceil(n_systems / systems_per_task) - 1).
# Compute  : measured for the earlier 12,000-clone feed-forward / mutual runs: about 2.2 h per system on 12 threads (6,000 h burn-in); about
#            2-2.5 h per task here. All 300 systems: about 8,000 CPU-hours. Memory: 46 GB peak with 3 systems at once.
# Disk     : about 62 MB per system file (staging, kept) + the archives: about 25 GB in total.
# Usage    : edit simulation_settings.json (and PY below if your python is elsewhere), then  sbatch run_simulate_12k_systems.sbatch
#            Nothing has to be exported or sourced. A resubmitted task skips the systems it already finished.
#
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --array=0-101
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=fig4_sim12k

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/fig4_sim12k_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"        # python of an environment with the twinfer package
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/identifying_motifs/simulation_code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_fig4_12k_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_12k_systems.py
echo "finished $(date)"
