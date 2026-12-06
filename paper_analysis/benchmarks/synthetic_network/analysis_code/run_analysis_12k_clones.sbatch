#!/bin/bash
# [2026-12-02] One step of run_analysis_12k_clones.py on the 12,000-clone synthetic set (settings: analysis_settings_12k_clones.json).
#   prepare : check (stops if a simulation file is missing or doubled) + TwINFER scores + BEELINE inputs + SPEARMAN baseline
#   metrics : compute_metrics.py (undirected + directed), after the BEELINE runs (../../beeline/run_beeline_synthetic_12k_clones.sbatch)
#   metrics_extra : [2026-12-03] compute_metrics_signed.py + compute_metrics_undirected_two_time.py --set synthetic (signed and mean-metric radars)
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
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/synthetic_network/analysis_data_12k_clones/logs/%x_%j.log

set -euo pipefail
STEP=${1:?step: prepare or metrics (see run_analysis_12k_clones.py)}
SETTINGS=analysis_settings_12k_clones.json
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/benchmarks/synthetic_network/analysis_code
PY=$(/usr/bin/python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['python'])" "$SETTINGS")
echo "step $STEP; host $(hostname); started $(date)"
/usr/bin/time -v "$PY" run_analysis_12k_clones.py "$SETTINGS" "$STEP"
echo "finished $(date)"
