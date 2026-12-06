#!/bin/bash
# Fan-in motif (1 -> 3, 2 -> 3; not in Figure 4): 100 systems of 12,000 clones with the model of the figure motifs, stored as
# <output_dir>/fan_in.tar.gz (simulate_12k_systems.py with fan_in_settings.json; model in simulation_configs.py).
#
# Tasks    : 34 blocks of 3 systems (the last has 1); the 3 systems of a task run at the same time with 16 numba threads each.
# Compute  : as the Figure 4 motifs: about 2.2 h per 12,000-clone system on 12 threads (6,000 h burn-in), about 2-2.5 h per task;
#            100 systems: about 2,700 CPU-hours. Memory: 46 GB peak with 3 systems at once.
# Disk     : about 62 MB per system file (staging, kept) + the archive: about 8 GB.
# Usage    : edit fan_in_settings.json (and PY below if your python is elsewhere), then  sbatch run_simulate_fan_in_12k_systems.sbatch
#            A resubmitted task skips the systems it already finished.
#
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --array=0-33
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=fan_in_sim12k
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/logs/fan_in_sim12k_%A_%a.log

set -euo pipefail
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python        # python of an environment with the twinfer package
cd /gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/identifying_motifs/simulation_code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_fan_in_12k_${SLURM_ARRAY_TASK_ID}"
echo "task $SLURM_ARRAY_TASK_ID; host $(hostname); started $(date)"
"$PY" simulate_12k_systems.py fan_in_settings.json
echo "finished $(date)"
