#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -J hpsc_pdf_q05
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/logs/%x_%j.out
# [2026-11-26, user: "add 0.5"] NOT FINAL. matched_null_pdf_rule_per_tf.py (PDF direction rule, same settings and seeds as the q03 run 3916569) on the any-cell TF pairs with 0 h heritability q_h0 <= 0.5
# for the TF and the target AND h > 0 in both (QMAX=0.5, HPOS=1, TFONLY=1): q_h0 is capped at 0.5 (h clipped at 0, one-sided test), so 0.5 = no h filter; pairs with h = 0 are dropped because k = C_0h / h is undefined (p_dir = 1, never called).
# Expected 43,733 pairs (6,406 of them = the q03 set). q03 took 8.5 min for 6,406 pairs (fixed costs included) -> ~0.5-1 h here; 32 GB (the 1,281-pair run peaked at 3.0 GB); 4 h limit.
# Checks afterwards (not in this job): the 6,406 pairs with q_h0 <= 0.3 must reproduce the q03 p_dir_fw / p_dir_rv (identical up to the Monte-Carlo noise seen before: 12 of 2,399 pairs differed, all p > 0.07).
# Output matched_null_20261122_newpkg_anycell/pdf_rule_per_tf_tfonly_q05hpos/pairs.csv.gz
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; cd $R
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 FOLDER=matched_null_20261122_newpkg_anycell TFONLY=1 QMAX=0.5 HPOS=1 OUTTAG=_q05hpos FAST=1
/usr/bin/time -v /home/gzu5140/.conda/envs/twinfer-code/bin/python -u $R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024/matched_null_pdf_rule_per_tf.py
