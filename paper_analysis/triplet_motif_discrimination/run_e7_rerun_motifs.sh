#!/bin/bash
# Re-simulates Feed_forward and Mutual_regulation after the k_on_eff fix (supplement eqs. E5-E7): 100 replicates each.
# Fan_out has no gene with 2 same-sign regulators, so it is not re-run.
# Same settings as the 1000-replicate run (simulate_1k.py: median parameter row 0, 6000 cells, 6000 h burn-in, 48 h twins).
# 10 array tasks x 20 replicates, 4 workers x 12 cores per task; about 8 h per task.
# The replicate list is motif_g_list.txt: global index g = 1000*motif + replicate (1000-1099 Feed_forward, 2000-2099 Mutual_regulation).
# Usage (source env.sh first; sbatch passes the environment):  sbatch run_e7_rerun_motifs.sh
# The simulation_before_division file is written only for replicate 0 of each motif, and only if it fails the steady-state check.
# Resumable: a replicate whose output file exists is skipped, so a timed-out task can be resubmitted.
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=50
#SBATCH --mem=100GB
#SBATCH --time=24:00:00
#SBATCH --job-name=e7_motifs
#SBATCH --array=0-9
#SBATCH --output=/projects/b1255/hzhang/TwINFER_KA/simulation_data/e7_rerun/logs/%x_%A_%a.out
#SBATCH --error=/projects/b1255/hzhang/TwINFER_KA/simulation_data/e7_rerun/logs/%x_%A_%a.err
set -euo pipefail
: "${TWINFER_CODE_ROOT:?source env.sh before sbatch}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="${TWINFER_PROJECT_ROOT}/simulation_data/e7_rerun/motifs"
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/paper_analysis/triplet_motif_discrimination/run_1k_per_motif_multicore.py" \
    --slice "${SLURM_ARRAY_TASK_ID:-0}" --n-slices 10 --jobs 4 --cores-per 12 --out "${OUT}" --g-file "${OUT}/motif_g_list.txt" --save-before-division 2 "$@"
