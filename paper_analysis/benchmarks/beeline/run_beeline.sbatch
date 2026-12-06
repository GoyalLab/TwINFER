#!/bin/bash
# BEELINE methods on the benchmark inputs (run_beeline.py; settings in beeline_settings.json). One array task = one (run, group) pair:
#   python run_beeline.py <settings> list   prints them (8 runs x 3 groups = 24 tasks with the full settings).
# Compute : main and grnboost2 run one BLRunner process per core (one network x replicate piece each); GENIE3 runs one piece at a time (~8 cores,
#           up to 33 GB). Resumable: finished methods (rankedEdges.csv present) are skipped, so resubmit a task that hit the time limit.
# Usage   : edit SETTINGS below (and the settings file), then  sbatch --array=0-<n_tasks - 1> run_beeline.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=beeline
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/beeline_configs/logs/%x_%A_%a.log

set -eo pipefail
HERE=/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/benchmarks/beeline
SETTINGS=$HERE/beeline_settings.json
PY=$(/usr/bin/python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['environment']['beeline_python'])" "$SETTINGS")
MODULES=$(/usr/bin/python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['environment']['modules']))" "$SETTINGS")
module load $MODULES
export PYTHONUNBUFFERED=1          # no thread limits: GENIE3 / GRNBoost2 run as in the original launchers
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date); settings $SETTINGS"
cd "$HERE"
/usr/bin/time -v "$PY" run_beeline.py "$SETTINGS" "$SLURM_ARRAY_TASK_ID"
echo "finished $(date)"
