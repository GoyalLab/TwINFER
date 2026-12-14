#!/bin/bash
# One step of run_analysis_12k_clones.py on the 12,000-clone synthetic set (settings: analysis_settings_12k_clones.json).
#   prepare : check (stops if a simulation file is missing or doubled) + TwINFER scores + BEELINE inputs + SPEARMAN baseline
#   metrics : compute_metrics.py (undirected + directed), after the BEELINE runs (../../beeline/run_beeline_synthetic_12k_clones.sbatch)
# Compute : measured on one file of each set (login node, 1 core): TwINFER 25 s and 0.5 GB per file (3 schemes), BEELINE inputs 5 s per file and scheme.
#           670 files: TwINFER ~20 min on 16 workers, inputs ~50 min (6 processes, the 480 cycle_chain files per scheme dominate), SPEARMAN ~20 min.
# Usage   : sbatch run_analysis_12k_clones.sbatch prepare      |      sbatch run_analysis_12k_clones.sbatch metrics
#           Nothing has to be exported or sourced. Resumable: existing outputs are skipped.
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=synth12k_analysis

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/analysis_data_12k_clones/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -euo pipefail
STEP=${1:?step: prepare or metrics (see run_analysis_12k_clones.py)}
SETTINGS=analysis_settings_12k_clones.json
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/benchmarks/synthetic_network/analysis_code
PY=$(/usr/bin/python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['python'])" "$SETTINGS")
echo "step $STEP; host $(hostname); started $(date)"
/usr/bin/time -v "$PY" run_analysis_12k_clones.py "$SETTINGS" "$STEP"
echo "finished $(date)"
