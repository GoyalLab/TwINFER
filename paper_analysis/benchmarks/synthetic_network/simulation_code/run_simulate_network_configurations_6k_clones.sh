#!/bin/bash
# Launcher of simulate_network_configurations_6k_clones.py: 6,000 clones per network, 10 replicates; six_gene_random_networks (15 topologies) and cycle_chain_autoreg_networks (48 topologies).
# Usage (source env.sh first; sbatch passes the environment; the array size must match the second argument):
#   sbatch --array=0-7  run_simulate_network_configurations_6k_clones.sh six_gene_random_networks 8     # 150 simulations, about 6-10 h per task
#   sbatch --array=0-11 run_simulate_network_configurations_6k_clones.sh cycle_chain_autoreg_networks 12    # 480 simulations, about 17 h per task
# Resumable: finished (network, replicate) files are skipped, so a timed-out task can be resubmitted.
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --job-name=configs_6k_clones
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.out" 2> "$LOG.err"
fi
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
SET="$1"
N_ARRAY_JOBS="$2"
shift 2
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/paper_analysis/benchmarks/synthetic_network/simulation_code/simulate_network_configurations_6k_clones.py" \
    --set "${SET}" --n_array_jobs "${N_ARRAY_JOBS}" --config_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
