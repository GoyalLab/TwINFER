#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=640G
#SBATCH -t 08:00:00
#SBATCH --job-name=real_data_distance_petracer
# real_data_analysis_and_melanoma, PEtracer E9.5 (replicates R1-R3 merged as one sample): PCA over ~1M cells (the merged matrix has > 2^31 non-zeros, hence 640 GB)
# and the sister-pair distances (sister = leaf cells under one parent node of the lineage tree; the h5td `clone` column is not used).
# Usage:  sbatch run_pca_and_pair_distance_petracer_E9.5.sbatch      Output: analysis_data/transcriptomic_distance_analysis/{pca5k,pair_distance}/mouse_embryo_PEtracer_E9.5*
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/analysis_data/transcriptomic_distance_analysis/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-0}"
    exec > "$LOG.out" 2> "$LOG.err"
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
cd ${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/analysis_code/transcriptomic_distance_analysis
echo "[$(date)] mouse_embryo_PEtracer_E9.5: pca5k"; $PY pca_on_top_5000_variable_genes.py --no-combine mouse_embryo_PEtracer_E9.5 || exit 1
echo "[$(date)] mouse_embryo_PEtracer_E9.5: pair_distance"; $PY distance_of_clonal_and_random_pairs.py --no-combine mouse_embryo_PEtracer_E9.5 || exit 1
echo "[$(date)] done"
