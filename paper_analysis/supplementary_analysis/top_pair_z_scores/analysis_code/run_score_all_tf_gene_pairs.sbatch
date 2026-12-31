#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --job-name=all_pairs_score
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=04:00:00
# z-scores of every TF-gene pair (no ChIP filter), one dataset per array task, slowest first. Arguments: GROUP (standard | big | fm01) MODE (full | test | score | parts | combine) [DATA_FOLDER] [N_PARTS].
#   full, tested datasets : sbatch --parsable --array=0-9 run_score_all_tf_gene_pairs.sbatch standard full
#   test, 10 TFs, PEtracer : sbatch --parsable --array=0 --mem=150G --cpus-per-task=4 --time=01:00:00 run_score_all_tf_gene_pairs.sbatch big test
#   test, 10 TFs, others  : sbatch --parsable --array=1-3 --mem=24G --cpus-per-task=4 --time=01:00:00 run_score_all_tf_gene_pairs.sbatch big test
#   FM01 (833,260 pairs to shuffle, ~260 CPU-h): score, then parts (array = part number), then combine:
#     sbatch --parsable --array=0 --time=00:30:00 run_score_all_tf_gene_pairs.sbatch fm01 score
#     sbatch --parsable --array=0-5 --cpus-per-task=24 --mem=80G run_score_all_tf_gene_pairs.sbatch fm01 parts "" 6
#     sbatch --parsable --array=0 --cpus-per-task=2 run_score_all_tf_gene_pairs.sbatch fm01 combine "" 6
set -eu
: "${TWINFER_PROJECT_ROOT:?source env.sh first}"; PY="${TWINFER_PYTHON:?source env.sh first}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$1" in
  standard) DS=(t_cell_Michaels_T2 breast_cancer_Watermelon_naive mouse_LSK_LARRY_d6 mouse_LSK_LARRY_d2 t_cell_Michaels_T1 mouse_LSK_LARRY_d4 hESC_0h hESC_15h mouse_embryo_DTT_E13.5 melanoma_untreated_FM06);;
  big) DS=(mouse_embryo_PEtracer_E9.5 melanoma_xenograft_SpaceBar mouse_LSK_CellTag_d4 mouse_LSK_CellTag_d2);;
  fm01) DS=(melanoma_treated_FM01);;
esac
if [ "$2" = parts ]; then D=${DS[0]}; else D=${DS[$SLURM_ARRAY_TASK_ID]}; fi      # parts: the first dataset of the group
DATA=$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/top_pair_z_scores/analysis_data
OUT=${3:-$DATA}/all_tf_gene_pairs
EXTRA=""; if [ "$2" = test ]; then OUT=${OUT}_test; EXTRA="--max-tfs 10 --max-shuffles-tested 20"; fi
mkdir -p "$OUT/logs"; exec > "$OUT/logs/${D}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1
HERE=${TWINFER_CODE_ROOT:?source env.sh first}/paper_analysis/supplementary_analysis/top_pair_z_scores/analysis_code
case "$2" in
  score)   STEPS="--score";;
  parts)   STEPS="--shuffle --part $SLURM_ARRAY_TASK_ID --n-parts $4";;
  combine) STEPS="--shuffle --combine --n-parts $4";;
  *)       STEPS="--score --shuffle $EXTRA";;
esac
/usr/bin/time -v $PY $HERE/score_all_tf_gene_pairs.py --dataset "$D" --out "$OUT" --workers "$SLURM_CPUS_PER_TASK" $STEPS
