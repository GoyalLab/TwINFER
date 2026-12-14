#!/bin/bash
# GENIE3 leaf-size scan, larger leaf sizes 1000, 2000, 5000 (same script and settings as run_genie3_leaf_scan.sbatch; 10 replicates, 1,000 trees, one process per replicate).
# Outputs get the suffix _large (genie3_leaf_scan_*_large.*). Large leaves grow shallow trees: much faster and smaller than the first scan (which took 1 h 4 min, 40 GB requested).
# Set A (6,000 cells): at leaf 2000 and 5000 every importance came out 0 (no tree split; seen in all 10 replicates) -> the metrics are NaN (not ranked).   Usage: source env.sh; sbatch run_genie3_leaf_scan_large.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --job-name=fig1net_g3scan_large

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/figure_1_network/analysis_data/logs"; mkdir -p "$LOG_DIR"
    exec > "$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-0}.log" 2>&1
fi
set -eo pipefail
HERE=$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/figure_1_network/analysis_code
export PYTHONPATH=$TWINFER_PROJECT_ROOT/code/TwINFER/package:$TWINFER_PROJECT_ROOT/code/TwINFER${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$HERE"
echo "host $(hostname); started $(date)"
/home/gzu5140/.conda/envs/twinfer-code/bin/python genie3_leaf_scan.py --trees 1000 --leaves 1000 2000 5000 --jobs 10 --output_suffix _large
echo "finished $(date)"
