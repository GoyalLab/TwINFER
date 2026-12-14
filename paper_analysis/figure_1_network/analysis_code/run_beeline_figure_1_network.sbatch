#!/bin/bash
# BEELINE methods (PIDC, PPCOR, SCODE, SCSGL, PEARSON, GRNBoost2, GENIE3; seed 0) on the 14-gene figure-1 network: 10 replicates x 24,000 cells, schemes t20_all and t1_t20.
# One array task = one (scheme, group) pair of beeline_settings_figure_1_network.json (python run_beeline.py <settings> list): 0 t20_all main, 1 t20_all grnboost2, 2 t20_all genie3, 3-5 the same for t1_t20.
# Resumable: finished methods (rankedEdges.csv present) are skipped, so resubmit a task that hit the time limit.
# Needs the BEELINE inputs of run_figure_1_network_inference.py (beeline_inputs).   Usage: source env.sh; sbatch --array=0-5 run_beeline_figure_1_network.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --job-name=fig1net_beeline

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/figure_1_network/analysis_data/logs"; mkdir -p "$LOG_DIR"
    exec > "$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}.log" 2>&1
fi
set -eo pipefail
HERE=$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis
SETTINGS=$HERE/figure_1_network/analysis_code/beeline_settings_figure_1_network.json
PY=$(/usr/bin/python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['environment']['beeline_python'])" "$SETTINGS")
MODULES=$(/usr/bin/python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['environment']['modules']))" "$SETTINGS")
module load $MODULES
export PYTHONUNBUFFERED=1
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date); settings $SETTINGS"
cd "$HERE/benchmarks/beeline"
/usr/bin/time -v "$PY" run_beeline.py "$SETTINGS" "$SLURM_ARRAY_TASK_ID"
echo "finished $(date)"
