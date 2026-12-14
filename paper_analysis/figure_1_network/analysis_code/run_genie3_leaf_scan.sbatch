#!/bin/bash
# GENIE3 leaf-size scan, 10 replicates, 1,000 trees (as arboreto GENIE3): python genie3_leaf_scan.py. One process (one core) per replicate.
# Measured locally: one forest (1,000 trees, 24,000 cells, leaf 1) 31 s and 1.5 GB; ~2 GB per process in the scan -> 10 processes ~20 GB (16 GB stalled job 5862402). 14 targets x 2 data sets x 9 leaf sizes (leaf sizes >= 20 are faster) -> about 50-60 min per replicate.
# Usage: source env.sh; sbatch run_genie3_leaf_scan.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --job-name=fig1net_g3scan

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
/home/gzu5140/.conda/envs/twinfer-code/bin/python genie3_leaf_scan.py --trees 1000 --jobs 10
echo "finished $(date)"
