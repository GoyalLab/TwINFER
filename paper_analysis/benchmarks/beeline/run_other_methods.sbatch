#!/bin/bash
# The other network-inference methods on all benchmark data. One array task = one run with one group of methods; "python3 run_other_methods.py settings.json list" shows them.
# GENIE3 (tasks 2, 6, 10, ...) needs up to 18 GB per dataset, the other groups much less:
#     sbatch --array=0,1,3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,27,28,29,31 run_other_methods.sbatch
#     sbatch --array=2,6,10,14,18,22,26,30 --mem=120G run_other_methods.sbatch
# A task that reaches the time limit can be submitted again: finished results are skipped. Set the account and partition to your own.
#
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=other_methods

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
export TWINFER_CODE_ROOT="${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}"        # the repository (set by env.sh)
FOLDER="$TWINFER_CODE_ROOT/paper_analysis/benchmarks/beeline"
SETTINGS="${SETTINGS:-$FOLDER/settings.json}"      # another settings file: sbatch --export=ALL,SETTINGS=<file> ...
setting() { /usr/bin/python3 -c "import json, os, sys; s = json.loads(os.path.expandvars(open(sys.argv[1]).read())); print($1)" "$SETTINGS"; }
LOGS="$(setting 's["config_dir"]')/logs"; mkdir -p "$LOGS"
exec > "$LOGS/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
set -eo pipefail
module load $(setting '" ".join(s["environment"]["modules"])')
export PYTHONUNBUFFERED=1
cd "$FOLDER"
/usr/bin/time -v "$(setting 's["environment"]["beeline_python"]')" run_other_methods.py "$SETTINGS" "$SLURM_ARRAY_TASK_ID"
