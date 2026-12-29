#!/bin/bash
# 14-gene network of Figure 1: 10 replicates of 12,000 clones (simulate_figure_1_network_12k.py, settings in simulation_settings.json), one replicate per array task.
#
# Compute  : measured with 52 CPUs: 3 h 53 min - 4 h 05 min per replicate. A replicate that times out is lost (no checkpoint); resubmit it with --array=<k>.
# Memory   : 65.6 GB peak (12,000 clones x 6,000 h x 56 species x 8 bytes, doubled by the conversion to a table); 80 GB requested.
# Disk     : one csv per replicate (a few GB).
# Usage    : source env.sh (repository root), edit simulation_settings.json, then  sbatch run_simulate_figure_1_network_12k.sbatch   (a resubmitted task skips a replicate that already finished)
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --job-name=fig1net_12k

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/fig1net_12k_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # also used in simulation_settings.json
cd "$TWINFER_CODE_ROOT/paper_analysis/figure_1_network/simulation_code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_fig1net_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_figure_1_network_12k.py
echo "finished $(date)"
