#!/bin/bash
# Run one step of run_analysis.py as a SLURM job (settings: analysis_settings.json).
# Example : source env.sh; sbatch run_analysis.sbatch prepare
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=synth12k_analysis

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# write the log to the project folder
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/analysis_data_12k_clones/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
STEP=${1:?step (see run_analysis.py)}
SETTINGS=analysis_settings.json
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
cd "$TWINFER_CODE_ROOT/paper_analysis/benchmarks/synthetic_network/analysis_code"
PY=$(/usr/bin/python3 -c "import json, os, sys; print(os.path.expandvars(json.load(open(sys.argv[1]))['python']))" "$SETTINGS")
echo "step $STEP; host $(hostname); started $(date)"
/usr/bin/time -v "$PY" run_analysis.py "$SETTINGS" "$STEP"
echo "finished $(date)"
