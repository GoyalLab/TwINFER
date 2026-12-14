#!/bin/bash
# 14-gene network of Figure 1: 10 replicates of 12,000 clones (simulate_figure_1_network_12k.py, settings in simulation_settings.json), one replicate per array task.
#
# Compute  : measured on the 10-gene mixed networks at 12,000 clones on short with 52 CPUs: 2 h 09 min - 2 h 45 min (jobs 4467475, 4455578_105); scaled by gene count
#            (14 vs 10) this network needs about 3.0-3.9 h (estimate, not measured). The short limit is 4 h: little margin; a replicate that times out is lost
#            (no checkpoint) and is resubmitted with --array=<k>.
# Memory   : 12,000 clones x 6,000 h x (4 species x 14 genes) x 8 bytes, doubled by the conversion to a table: ~62 GiB (the formula reproduces the measured 15 GiB
#            for 3 genes and 45 GiB for 10 genes); 80 GB requested.
# Rerun    : first run (job 5491993, short, 4 h) measured 3 h 53 min - 4 h 05 min per replicate and 65.6 GB peak memory; tasks 0,1,3,4,5,6,7 timed out.
#            Rerun of those on normal with 6 h (original lines: partition short, array 0-9, time 04:00:00).
# Disk     : one csv per replicate (a few GB).
# Usage    : sbatch run_simulate_figure_1_network_12k.sbatch   (a resubmitted task skips a replicate that already finished)
#
#SBATCH --account=p32655
#SBATCH --partition=normal
#SBATCH --array=0,1,3,4,5,6,7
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
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/figure_1_network/simulation_code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_fig1net_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_figure_1_network_12k.py
echo "finished $(date)"
