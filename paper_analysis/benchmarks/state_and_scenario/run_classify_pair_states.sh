#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem 8GB
#SBATCH -t 00:30:00
# Pair-level multi-state call (classify_pair_states.py) for one kind (synthetic|real) and one time point; array task i = shard i of SHARDS (default 10).
# Resumable: a run whose output file exists is skipped, so a failed or timed-out task can simply be resubmitted.
# Usage (from the repository root, after `source env.sh`):
#   mkdir -p <logdir>; sbatch --array=0-9 --export=ALL,KIND=synthetic,TIME=48,SHARDS=10 --output=<logdir>/pairstates_%A_%a.out --error=<logdir>/pairstates_%A_%a.err run_classify_pair_states.sh
#   afterwards (login node): python classify_pair_states.py --kind synthetic --time 48 --combine
set -eo pipefail
: "${TWINFER_PROJECT_ROOT:?source env.sh first}"
: "${KIND:?KIND=synthetic or real}"
TIME="${TIME:-20}"; SHARDS="${SHARDS:-10}"; TASK="${SLURM_ARRAY_TASK_ID:-0}"
cd "${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}/paper_analysis/benchmarks/state_and_scenario"
PYTHON="${TWINFER_PYTHON:?source env.sh first (python of the twinfer env)}"
echo "[$(date)] kind $KIND time $TIME shard $TASK of $SHARDS, ${SLURM_CPUS_PER_TASK:-1} cpus"
"$PYTHON" classify_pair_states.py --kind "$KIND" --time "$TIME" --jobs "${SLURM_CPUS_PER_TASK:-1}" --shards "$SHARDS" --task "$TASK" ${LIMIT:+--limit $LIMIT}
echo "[$(date)] shard $TASK finished"
