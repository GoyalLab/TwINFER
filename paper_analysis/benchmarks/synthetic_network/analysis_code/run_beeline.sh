#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -N 1
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem 32GB
#SBATCH -t 04:00:00
# BEELINE (PIDC, PPCOR, SCODE, SCSGL, PEARSON; GENIE3, GRNBoost2) on the 12,000 cells of one scheme. Which configs run is set by SCHEME, SETS, BEELINE_GROUPS and SHARDS (environment variables, see below);
# array task i = config i of the list (scheme, set, group, shard) that `python run_beeline.py ... --dry_run` prints for the same arguments.
# Resumable: finished datasets are skipped, so resubmit after a time-out. The short partition stops at 4 h (about 30 datasets per hour and method group for six genes); use --shards to split a config over tasks.
# Usage (from the repository root, after `source env.sh` and `export BEELINE_PYTHON=...`):
#   python run_beeline.py --schemes <scheme> --sets <sets> --groups <groups> --shards <n> --prepare_only            # writes inputs and configs once
#   mkdir -p <logdir>; sbatch --array=0-<n-1> --export=ALL,SCHEME=<scheme>,SETS="<sets>",BEELINE_GROUPS="<groups>",SHARDS=<n> --output=<logdir>/beeline_%A_%a.out --error=<logdir>/beeline_%A_%a.err run_beeline.sh
set -eo pipefail
: "${TWINFER_PROJECT_ROOT:?source env.sh first}"
: "${SCHEME:?SCHEME=t20_all or t1_t20}"
module load julia/1.10.2 R/4.2.3 ruby/3.1.0-gcc-4.8.5
cd "${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}/paper_analysis/benchmarks/synthetic_network/analysis_code"
PYTHON="${TWINFER_PYTHON:?source env.sh first (python of the twinfer env)}"
: "${BEELINE_PYTHON:?export BEELINE_PYTHON=<python of the BEELINE conda env>}"
SETS="${SETS:-six_gene_random_networks cycle_chain_autoreg_networks cycle_networks}"; BEELINE_GROUPS="${BEELINE_GROUPS:-main genie3_grnboost2}"; SHARDS="${SHARDS:-1}"
echo "[$(date)] scheme $SCHEME sets $SETS groups $BEELINE_GROUPS shards $SHARDS task $SLURM_ARRAY_TASK_ID"
"$PYTHON" run_beeline.py --schemes "$SCHEME" --sets $SETS --groups $BEELINE_GROUPS --shards "$SHARDS" --run_only --task "$SLURM_ARRAY_TASK_ID"
echo "[$(date)] task $SLURM_ARRAY_TASK_ID finished"
