#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -J hpsc_pdf_rule_per_tf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/logs/%x_%j.out
# [2026-11-23 night, user: "use the PDF rule for the per-TF stand-in test"] NOT FINAL. matched_null_pdf_rule_per_tf.py. --export: TEST (1 = 500 + 2,000 refinement re-pairings,
# 30 draws, sigma_k from 20 clones: checks only), DRAWS, NDRAW.
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; cd $R
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "TEST=${TEST:-} DRAWS=${DRAWS:-} NDRAW=${NDRAW:-}"
/usr/bin/time -v /home/gzu5140/.conda/envs/twinfer-code/bin/python -u $R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024/matched_null_pdf_rule_per_tf.py
