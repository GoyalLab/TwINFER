#!/bin/bash
# Launcher of simulate_cyclic_networks.py: the directed cycles of 3, 4, 5 and 6 genes (input_folder/cycle_networks/cycle_g3.txt ... cycle_g6.txt), 10 replicates of 6000 clones each.
# One array task per cycle size (task 0 = 3 genes ... task 3 = 6 genes); a task runs the 10 replicates one after the other.
# Usage (source env.sh first; sbatch passes the environment):   sbatch --array=0-3 run_simulate_cyclic_networks.sh
# Resumable: a replicate whose output file exists is skipped, so a timed-out task can be resubmitted.
## [2026-11-17 replaced: final simulation folder, no links] The log folder must exist before sbatch: mkdir -p $TWINFER_PROJECT_ROOT/simulation_data/cyclic_networks/logs
# The log folder must exist before sbatch: mkdir -p $TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/cyclic_logs
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=48GB
#SBATCH --time=12:00:00
#SBATCH --job-name=cyclic_networks
## [2026-11-17 replaced: final simulation folder, no links] SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/cyclic_networks/logs/%x_%A_%a.out
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/synthetic_network/simulation_data/cyclic_logs/%x_%A_%a.out
## [2026-11-17 replaced: final simulation folder, no links] SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/simulation_data/cyclic_networks/logs/%x_%A_%a.err
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/benchmarks/synthetic_network/simulation_data/cyclic_logs/%x_%A_%a.err
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
: "${TWINFER_PYTHON:?source env.sh before sbatch}"
: "${TWINFER_PROJECT_ROOT:?source env.sh before sbatch}"
SIZES=(3 4 5 6)
N="${SIZES[${SLURM_ARRAY_TASK_ID}]}"
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/paper_analysis/benchmarks/synthetic_network/simulation_code/simulate_cyclic_networks.py" \
    --input_matrix "${TWINFER_PROJECT_ROOT}/final_figure_data/benchmarks/synthetic_network/input_folder/cycle_networks/cycle_g${N}.txt" --threads "${SLURM_CPUS_PER_TASK}"
