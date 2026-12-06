#!/bin/bash
#SBATCH --account=p32655
#SBATCH --partition=normal
#SBATCH --job-name=fig5_melanoma_pair_z
#SBATCH --array=0-33
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/melanoma_tf_enrichment_gsea/logs/%x_%A_%a.log
# Figure 5 (real_data_analysis_and_melanoma), melanoma TF-target pairs: score_tf_target_pairs.py, one part per array task.
#   tasks 0-31  = FM01 (vemurafenib-treated) parts 0-31 of 32 (plan.csv: 372.7 CPU-h in total -> ~11.6 h per part; largest single TF 3.2 h)
#   tasks 32-33 = FM06 (untreated) parts 0-1 of 2 (3.9 CPU-h in total)
# Before: python score_tf_target_pairs.py --dataset FM01 --plan ; same for FM06 (writes <DS>/plan.csv; login node, a few minutes).
# After:  python score_tf_target_pairs.py --dataset FM01 --combine --n-parts 32 ; ... --dataset FM06 --combine --n-parts 2
#         then build_pair_lists.py and plot_code/plot_melanoma_{venn,tf_enrichment}.py.
# Usage:  mkdir -p <analysis_data>/melanoma_tf_enrichment_gsea/logs; sbatch run_score_tf_target_pairs.sbatch
set -eu
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python3          # conda activate does not work in batch jobs: call the environment's python directly
t=$SLURM_ARRAY_TASK_ID
if [ "$t" -lt 32 ]; then DS=FM01; PART=$t; NP=32; else DS=FM06; PART=$((t - 32)); NP=2; fi
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/analysis_code/melanoma_tf_enrichment_gsea
echo "[$(date)] $DS part $PART of $NP"
$PY score_tf_target_pairs.py --dataset $DS --part $PART --n-parts $NP
echo "[$(date)] done"
