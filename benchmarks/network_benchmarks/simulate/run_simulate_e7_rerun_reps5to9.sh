#!/bin/bash
# Launcher of simulate_e7_rerun_reps5to9.py: replicates 5-9 of the benchmark networks after the k_on_eff fix (supplement eqs. E5-E7).
# Usage (source env.sh first; sbatch passes the environment; the array size must match the second argument):
#   sbatch --array=0-7  run_simulate_e7_rerun_reps5to9.sh network_sweep_final 8    # 75 simulations, about 6-10 h per task
#   sbatch --array=0-11 run_simulate_e7_rerun_reps5to9.sh mixed_network_sweep 12   # 180 simulations, about 13 h per task
# Resumable: finished (network, replicate) files are skipped, so a timed-out task can be resubmitted.
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --job-name=e7_reps5to9
#SBATCH --output=/projects/b1255/hzhang/TwINFER_KA/simulation_data/e7_rerun/logs/%x_%A_%a.out
#SBATCH --error=/projects/b1255/hzhang/TwINFER_KA/simulation_data/e7_rerun/logs/%x_%A_%a.err
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
SET="$1"
N_ARRAY_JOBS="$2"
shift 2
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/benchmarks/network_benchmarks/simulate/simulate_e7_rerun_reps5to9.py" \
    --set "${SET}" --n_array_jobs "${N_ARRAY_JOBS}" --config_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
