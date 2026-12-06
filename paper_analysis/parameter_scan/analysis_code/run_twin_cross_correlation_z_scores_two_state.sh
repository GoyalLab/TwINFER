#!/bin/bash
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --job-name=scan_direction_2state
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/logs/scan_direction_2state_%j.out
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/logs/scan_direction_2state_%j.err

# Cross-time z-scores (z_dag) of the two-state parameter-scan systems A_B, A_to_B and A_rep_B.
#
# Figure      : parameter_scan (how often both cross-time z-scores are significant when there is one edge, or none, but several states).
# What it does: runs twin_cross_correlation_z_scores.py --two-state on the 25,000 two-state systems of each of the three topologies
#               (75,000 systems; each combines two single-state simulations). About 0.15 s per system: ~3 CPU hours in total.
# Output      : final_figure_data/parameter_scan/analysis_data/twin_cross_correlation_z_scores_two_state.csv
# Usage       : source code/TwINFER/env.sh          # sets TWINFER_PROJECT_ROOT, TWINFER_PYTHON
#               sbatch run_twin_cross_correlation_z_scores_two_state.sh
set -euo pipefail
: "${TWINFER_PROJECT_ROOT:?source code/TwINFER/env.sh before submitting}"
PY="${TWINFER_PYTHON:-/home/gzu5140/.conda/envs/twinfer-code/bin/python}"
SCRIPT="$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/parameter_scan/analysis_code/twin_cross_correlation_z_scores.py"

"$PY" "$SCRIPT" --two-state --jobs "${SLURM_NTASKS:-32}"
