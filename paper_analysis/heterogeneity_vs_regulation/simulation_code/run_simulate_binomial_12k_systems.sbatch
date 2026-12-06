#!/bin/bash
# Figure 2 (heterogeneity_vs_regulation), binomial division: the six single-state / two-state configurations, 100 systems of 12,000 clones
# each, with the mother's mRNA and protein counts split binomially (p 0.5) between the sisters instead of copied. Stored as
# <output_dir>/<configuration>.tar.gz (simulate_12k_systems.py with binomial_settings.json; models in simulation_configs.py).
#
# Tasks    : 30 = 6 configurations x 5 blocks of 20 systems; 4 systems at a time with 10 numba threads each (5 rounds per task).
# Compute  : measured (2026-11-29, 10 threads, 2 systems at a time) per 12,000-clone system: A_B_low_k_on 1.4, A_B 6.6, A_to_B_low_k_on
#            7-10, A_B_high_k_on 15, A_to_B 15, A_to_B_high_k_on 22-25 min; a task of 20 systems in 5 rounds: 7 min - 2 h.
#            All 600 systems about 1,160 CPU-hours. Memory about 2.6 GB per running system. Finished systems are skipped.
# Disk     : about 34 GB (staging files kept + archives).
# Usage    : edit binomial_settings.json (and PY below if your python is elsewhere), then  sbatch run_simulate_binomial_12k_systems.sbatch
#            A resubmitted task skips the systems it already finished.
#
#SBATCH --account=p32655
#SBATCH --partition=short
#SBATCH --array=0-29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --job-name=fig2_binom12k
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/logs/fig2_binom12k_%A_%a.log

set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python        # python of an environment with the twinfer package
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/heterogeneity_vs_regulation/simulation_code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_fig2_binom12k_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_12k_systems.py binomial_settings.json
echo "finished $(date)"
