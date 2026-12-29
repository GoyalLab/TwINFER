#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#SBATCH -J e2_singletcode_union_labels
# singletCode on the union of both samples of the 2-way endoderm dataset with the across-sample step (helpers/endo2_cross_sample_singletcode.py,
# the collaborator's sequence executed verbatim); writes $OUT/clone_labels_union_reads.csv with the top-barcode label and the label of all
# barcodes of the cell joined. Env from the submission: OUT, ENDO_S3, ENDO_BCCOL, ENDO_OTHER_TABLES, ENDO_KW.
# Sized from job 8327079 (2 min 56, 5.0 GB, 1 core).
set -uo pipefail
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log file in the project folder (made here, so a missing folder cannot make the job fail)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/logs"; mkdir -p "$LOG_DIR"
    exec > "$LOG_DIR/e2_singletcode_union_labels_${SLURM_JOB_ID}.out" 2>&1
fi
cd "$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/raw_data/Transcriptomic_Distance"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
"${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}" "$TWINFER_CODE_ROOT/paper_analysis/hesc_data_analysis/preprocessing_code/original_scripts/endo2_cross_sample_singletcode.py"; rc=$?; echo "UNION_LABELS_DONE rc=$rc $(date)"; exit $rc
