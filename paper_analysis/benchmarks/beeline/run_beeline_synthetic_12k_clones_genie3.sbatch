#!/bin/bash
# GENIE3 tasks (2,5,8,11,14,17) of the 12k synthetic set on genomics: 6 GENIE3 processes at a time (settings: genie3 workers 6),
#   measured 1.5 min, 17.7 GB, ~4 cores per 10-gene 24,000-cell piece (job 4541218) -> 6 x 18 GB = 106 GB; cycle_chain (480 pieces) ~2 h.
#   Copy of run_beeline_synthetic_12k_clones.sbatch with account/partition/memory/time changed.
# BEELINE methods on the benchmark inputs (run_beeline.py; settings in beeline_settings.json). One array task = one (run, group) pair:
#   python run_beeline.py <settings> list   prints them (6 runs x 3 groups = 18 tasks).
# Compute : main and grnboost2 run one BLRunner process per core (one network x replicate piece each); GENIE3 runs one piece at a time (~8 cores,
#           up to 33 GB). Resumable: finished methods (rankedEdges.csv present) are skipped, so resubmit a task that hit the time limit.
# Usage   : edit SETTINGS below (and the settings file), then  sbatch --array=0-<n_tasks - 1> run_beeline.sbatch
#
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --job-name=beeline12k_genie3

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/analysis_data_12k_clones/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -eo pipefail
HERE=$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/benchmarks/beeline
SETTINGS=$HERE/beeline_settings_synthetic_12k_clones.json
PY=$(/usr/bin/python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['environment']['beeline_python'])" "$SETTINGS")
MODULES=$(/usr/bin/python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['environment']['modules']))" "$SETTINGS")
module load $MODULES
export PYTHONUNBUFFERED=1          # no thread limits: GENIE3 / GRNBoost2 run as in the original launchers
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date); settings $SETTINGS"
cd "$HERE"
/usr/bin/time -v "$PY" run_beeline.py "$SETTINGS" "$SLURM_ARRAY_TASK_ID"
echo "finished $(date)"
