#!/bin/bash
# Launcher: simulate_real_networks_rule_model.py (tau-leap, exact promoter step, dt 0.025 h), 12000 cells = 12000 twin pairs per division, 7 networks x 3 replicates.
# Usage (source env.sh first; sbatch passes the environment):  sbatch --array=0-20 run_simulate_real_networks_rule_model_12k.sh
# Resumable: a replicate with a metadata file is skipped, so a timed-out task can be resubmitted.
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB
#SBATCH --time=04:00:00
#SBATCH --job-name=rule_model_12k
#SBATCH --output=/projects/b1255/hzhang/TwINFER_KA/simulation_data/real_networks_rule_model_12k/logs/%x_%A_%a.out
#SBATCH --error=/projects/b1255/hzhang/TwINFER_KA/simulation_data/real_networks_rule_model_12k/logs/%x_%A_%a.err
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/benchmarks/network_benchmarks/simulate/simulate_real_networks_rule_model.py" --config_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
