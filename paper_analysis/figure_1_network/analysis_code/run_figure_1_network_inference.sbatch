#!/bin/bash
# TwINFER scores (t20_all, t1_t20, directed) and BEELINE inputs of the 14-gene figure-1 network: python run_figure_1_network_inference.py prepare.
# Measured locally (1 replicate, 1 process, all steps): 82 s and 0.65 GB peak. 10 replicates on 10 workers: ~7 GB, a few minutes. Resumable.   Usage: source env.sh; sbatch run_figure_1_network_inference.sbatch
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --job-name=fig1net_prepare

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/figure_1_network/analysis_data/logs"; mkdir -p "$LOG_DIR"
    exec > "$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-0}.log" 2>&1
fi
set -eo pipefail
HERE=$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/figure_1_network/analysis_code
export PYTHONPATH=$TWINFER_PROJECT_ROOT/code/TwINFER/package:$TWINFER_PROJECT_ROOT/code/TwINFER${PYTHONPATH:+:$PYTHONPATH}
cd "$HERE"
echo "host $(hostname); started $(date)"
/home/gzu5140/.conda/envs/twinfer-code/bin/python run_figure_1_network_inference.py prepare
echo "finished $(date)"
