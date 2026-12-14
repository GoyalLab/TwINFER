#!/bin/bash
# Copy of run_beeline.sbatch for the 12,000-clone synthetic set (only SETTINGS and the log folder differ).
# main + grnboost2 tasks (0,1,3,4,6,7,9,10,12,13,15,16) on short, 32 cores: measured per 10-gene 24,000-cell piece (job 4541218) main 3.3 min
#   (SCODE 2.2), GRNBoost2 0.7 min, < 0.6 GB; largest task (cycle_chain main, 480 pieces) ~1 h. GENIE3 tasks: run_beeline_synthetic_12k_clones_genie3.sbatch.
# BEELINE methods on the benchmark inputs (run_beeline.py; settings in beeline_settings.json). One array task = one (run, group) pair:
#   python run_beeline.py <settings> list   prints them (6 runs x 3 groups = 18 tasks).
# Compute : main and grnboost2 run one BLRunner process per core (one network x replicate piece each); GENIE3 runs one piece at a time (~8 cores,
#           up to 33 GB). Resumable: finished methods (rankedEdges.csv present) are skipped, so resubmit a task that hit the time limit.
# Usage   : edit SETTINGS below (and the settings file), then  sbatch --array=0-<n_tasks - 1> run_beeline.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=beeline12k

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
