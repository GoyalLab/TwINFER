#!/bin/bash
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=24GB
#SBATCH --time=02:00:00
#SBATCH --job-name=scan_direction_z
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/logs/scan_direction_z_%j.out
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/logs/scan_direction_z_%j.err

# Cross-time z-scores (z_dag) of the parameter-scan systems A_to_B and A_rep_B, twin pairs and random pairs.
#
# Figure      : parameter_scan (direction ROC).
# What it does: runs twin_cross_correlation_z_scores.py on the 25,000 single-state systems of each topology (50,000 systems), once with the
#               twin pairs and once with the random-pair control (--break-twins). About 0.15 s per system: ~4.5 CPU hours in total.
# Output      : final_figure_data/parameter_scan/analysis_data/twin_cross_correlation_z_scores[_random_pairs].csv
# Usage       : source code/TwINFER/env.sh          # sets TWINFER_PROJECT_ROOT, TWINFER_PYTHON
#               sbatch run_twin_cross_correlation_z_scores.sh
set -euo pipefail
: "${TWINFER_PROJECT_ROOT:?source code/TwINFER/env.sh before submitting}"
PY="${TWINFER_PYTHON:-/home/gzu5140/.conda/envs/twinfer-code/bin/python}"
SCRIPT="$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/parameter_scan/analysis_code/twin_cross_correlation_z_scores.py"

"$PY" "$SCRIPT" --jobs "${SLURM_NTASKS:-32}"
"$PY" "$SCRIPT" --jobs "${SLURM_NTASKS:-32}" --break-twins
