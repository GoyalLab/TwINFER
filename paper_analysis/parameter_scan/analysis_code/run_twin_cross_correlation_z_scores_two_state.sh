#!/bin/bash
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --job-name=scan_direction_2state

# Cross-time z-scores (z_dag) of the two-state parameter-scan systems A_B, A_to_B and A_rep_B.
#
# Figure      : parameter_scan (how often both cross-time z-scores are significant when there is one edge, or none, but several states).
# What it does: runs twin_cross_correlation_z_scores.py --two-state on the 25,000 two-state systems of each of the three topologies
#               (75,000 systems; each combines two single-state simulations). About 0.15 s per system: ~3 CPU hours in total.
# Output      : final_figure_data/parameter_scan/analysis_data/twin_cross_correlation_z_scores_two_state.csv
# Usage       : source code/TwINFER/env.sh          # sets TWINFER_PROJECT_ROOT, TWINFER_PYTHON
#               sbatch run_twin_cross_correlation_z_scores_two_state.sh
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/simulation_data/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/scan_direction_2state_${SLURM_JOB_ID:-0}"
    exec > "$LOG.out" 2> "$LOG.err"
fi
set -euo pipefail
: "${TWINFER_PROJECT_ROOT:?source code/TwINFER/env.sh before submitting}"
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
SCRIPT="$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/parameter_scan/analysis_code/twin_cross_correlation_z_scores.py"

"$PY" "$SCRIPT" --two-state --jobs "${SLURM_NTASKS:-32}"
