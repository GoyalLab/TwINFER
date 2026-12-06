#!/bin/bash
# Launcher: simulate_real_networks_rule_model_ssa.py (exact Gillespie SSA of the baseline 'or' model) for all seven networks, 10 replicates each = 70 array tasks,
# task index = 10 * network + replicate (network order mCAD, VSC, HSC, GSD, B_cell_activation, EMT, Pluripotent: 0-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69).
# 12,000 clones; one division at the hour used for inference (200 h, EMT 600 h); twins saved every hour 0-48 h.
# Output: $TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/<net>/ (create the logs folder first).
# Usage:
#   mkdir -p /gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/logs
#   cd <any folder except /tmp>; sbatch --array=0-69 run_simulate_real_networks_rule_model_ssa.sh
# Extra arguments are passed to the python script (tests only, e.g. --n_cells 30 --burn_hours 5 --output_root DIR).
# Resumable: a replicate with a metadata file is skipped. Test run (16 cores, 14 h twins): mCAD 24 min, VSC 32 min per replicate.
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=8GB
#SBATCH --time=12:00:00
#SBATCH --job-name=ssa_or_12k
## [2026-11-17 replaced: final simulation folder, no links] #SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/real_networks_rule_model_ssa_or_12k/logs/%x_%A_%a.out
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/logs/%x_%A_%a.out
## [2026-11-17 replaced: final simulation folder, no links] #SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/real_networks_rule_model_ssa_or_12k/logs/%x_%A_%a.err
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/logs/%x_%A_%a.err
set -euo pipefail
PROJECT=/gpfs/projects/b1255/hzhang/TwINFER_KA
CODE=$PROJECT/code/TwINFER
NETS=(mCAD VSC HSC GSD B_cell_activation EMT Pluripotent)
TASK=${SLURM_ARRAY_TASK_ID:-0}
export PYTHONPATH="$CODE/package:$CODE" TWINFER_DATA_ROOT=$PROJECT/analysis_data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
# --network ${NETS[$((TASK / 10))]} --rep $((TASK % 10)) --output_root $PROJECT/simulation_data/real_networks_rule_model_ssa_or_12k "$@"   # [2026-11-17 replaced: final simulation folder, no links] (line 29 of the statement below)
/home/gzu5140/.conda/envs/twinfer-code/bin/python -u $CODE/paper_analysis/benchmarks/real_network/simulation_code/simulate_real_networks_rule_model_ssa.py \
  --network ${NETS[$((TASK / 10))]} --rep $((TASK % 10)) --output_root $PROJECT/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k "$@"
