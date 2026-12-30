#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=real_data_melanoma_pair_z
#SBATCH --array=0-33
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
# Figure 4 (real_data_analysis_and_melanoma), melanoma TF-target pairs: score_tf_target_pairs.py, one part per array task.
#   tasks 0-31  = treated (vemurafenib) parts 0-31 of 32 (plan.csv: 372.7 CPU-h in total -> ~11.6 h per part; largest single TF 3.2 h)
#   tasks 32-33 = untreated parts 0-1 of 2 (3.9 CPU-h in total)
# Before: python3 score_tf_target_pairs.py --dataset treated --plan ; same for untreated (writes plan.csv; login node, a few minutes).
# After:  python3 score_tf_target_pairs.py --dataset treated --combine --n-parts 32 ; ... --dataset untreated --combine --n-parts 2
#         then select_top_pairs_and_tf_enrichment.py and plot_code/plot_melanoma_{venn,tf_enrichment}.py.
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log files: written to the project folder. SLURM cannot create a folder or read a variable in an #SBATCH line, so the script does it:
#     the folder is made here, so a missing folder cannot make the job fail. (SLURM's own slurm-<jobid>.out in the submit folder only holds start-up errors.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/analysis_data/melanoma_tf_enrichment_gsea/logs"; mkdir -p "$LOG_DIR"
    LOG="$LOG_DIR/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}"
    exec > "$LOG.log" 2>&1
fi
set -eu
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"          # conda activate does not work in batch jobs: call the environment's python directly
t=$SLURM_ARRAY_TASK_ID
if [ "$t" -lt 32 ]; then DS=treated; PART=$t; NP=32; else DS=untreated; PART=$((t - 32)); NP=2; fi
cd ${TWINFER_CODE_ROOT:-$TWINFER_PROJECT_ROOT/code/TwINFER}/paper_analysis/real_data_analysis_and_melanoma/analysis_code/melanoma_tf_gene_pairs
echo "[$(date)] $DS part $PART of $NP"
$PY score_tf_target_pairs.py --dataset $DS --part $PART --n-parts $NP
echo "[$(date)] done"
