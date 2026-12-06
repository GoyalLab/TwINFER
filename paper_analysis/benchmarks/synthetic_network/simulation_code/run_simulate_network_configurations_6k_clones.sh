#!/bin/bash
# Launcher of simulate_network_configurations_6k_clones.py: 6,000 clones per network, 10 replicates; six_gene_random_networks (15 topologies) and cycle_chain_autoreg_networks (48 topologies).
# Usage (source env.sh first; sbatch passes the environment; the array size must match the second argument):
#   sbatch --array=0-7  run_simulate_network_configurations_6k_clones.sh six_gene_random_networks 8     # 150 simulations, about 6-10 h per task
#   sbatch --array=0-11 run_simulate_network_configurations_6k_clones.sh cycle_chain_autoreg_networks 12    # 480 simulations, about 17 h per task
# Resumable: finished (network, replicate) files are skipped, so a timed-out task can be resubmitted.
## [2026-11-17 replaced: final simulation folder, no links] The log folder must exist before sbatch: mkdir -p $TWINFER_PROJECT_ROOT/simulation_data/network_configurations_6k_clones/logs
# The log folder must exist before sbatch: mkdir -p $TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/logs
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --job-name=configs_6k_clones
## [2026-11-17 replaced: final simulation folder, no links] SBATCH --output=/projects/b1255/hzhang/TwINFER_KA/simulation_data/network_configurations_6k_clones/logs/%x_%A_%a.out
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/logs/%x_%A_%a.out
## [2026-11-17 replaced: final simulation folder, no links] SBATCH --error=/projects/b1255/hzhang/TwINFER_KA/simulation_data/network_configurations_6k_clones/logs/%x_%A_%a.err
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/logs/%x_%A_%a.err
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
SET="$1"
N_ARRAY_JOBS="$2"
shift 2
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/paper_analysis/benchmarks/synthetic_network/simulation_code/simulate_network_configurations_6k_clones.py" \
    --set "${SET}" --n_array_jobs "${N_ARRAY_JOBS}" --config_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
