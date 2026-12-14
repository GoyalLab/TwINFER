#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --array=0-7
#SBATCH --job-name=fig5_distance
# Figure 5 (real_data_analysis_and_melanoma), transcriptomic distance analysis: 5,000-HVG PCA (50 PCs) and clonal / random pair distances
# for ONE dataset per array task (the 9 datasets below; PeTrace E9.5 needs the large-memory job run_pca5k_and_pair_distance_PeTrace_E9.5.sbatch).
# Output: analysis_data/transcriptomic_distance_analysis/{pca5k,pair_distance}/ ; afterwards run build_distance_plot_data.py and plot_code/plot_transcriptomic_distance.py.
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/analysis_data/transcriptomic_distance_analysis/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.out" 2> "$LOG.err"
fi
# DATASETS=(FM01 FM06 Watermelon_naive hPSC_endo_yscher LARRY CellTag3 DTT_mouse Michaels_T1T2 SpaceBar)      # hPSC_endo_yscher archived 2026-12-07 (the hPSC panel is hpsc_data_analysis)
DATASETS=(FM01 FM06 Watermelon_naive LARRY CellTag3 DTT_mouse Michaels_T1T2 SpaceBar)
DS=${DATASETS[$SLURM_ARRAY_TASK_ID]}
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"          # conda activate does not work in batch jobs: call the environment's python directly
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/analysis_code/transcriptomic_distance_analysis
echo "[$(date)] $DS: pca5k"; $PY pca5k.py --no-combine $DS || exit 1
echo "[$(date)] $DS: pair_distance"; $PY pair_distance.py --no-combine $DS || exit 1
echo "[$(date)] $DS: done"
