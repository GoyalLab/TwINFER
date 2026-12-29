#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=13G
#SBATCH -t 0:12:00
#SBATCH -J e2_build_union
# The endo recipe on the 2-way run with singletCode on the pooled sheet of both samples and the across-sample criterion (ENDO_UNION=1); thresholds
# unchanged (clone_c5 = 5, 0, 30, 0; clone_id = singletCode defaults). Written to a new folder; the shipped files are not touched by this job.
# Sized from job 5202860 (the same build one sample at a time: 3 min 19, 9.4 GB, 2 min 43 CPU on 2 cores).
set -uo pipefail
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
# --- log file in the project folder (made here, so a missing folder cannot make the job fail)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/logs"; mkdir -p "$LOG_DIR"
    exec > "$LOG_DIR/e2_build_union_${SLURM_JOB_ID}.out" 2>&1
fi
cd "$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/raw_data/Transcriptomic_Distance"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
mkdir -p datasets/twinfer_2way_endo/union_build
ENDO_UNION=1 ENDO_CR="datasets/twinfer_2way_endo/cellranger_out" ENDO_S3="datasets/twinfer_2way_endo/sidereaction/stepThree" ENDO_OUT="datasets/twinfer_2way_endo/union_build" \
ENDO_KB="datasets/twinfer_2way_endo/kb_nac" ENDO_SAMPLES="TwINFER_endoT0:T0,TwINFER_endoT15:T15" \
ENDO_CRDIR="TwINFER_endoT0:TwINFER_endoT0,TwINFER_endoT15:TwINFER_endoT15" ENDO_PREFIX="endo2" "${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}" "$TWINFER_CODE_ROOT/paper_analysis/hesc_data_analysis/preprocessing_code/original_scripts/build_endo_dataset.py"
rc=$?; ls -la datasets/twinfer_2way_endo/union_build/; echo "BUILD_UNION_DONE rc=$rc $(date)"; exit $rc
