#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH -J hpsc_pdf_si2
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH --array=0-15
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/logs/%x_%A_%a.out
# [2026-12-03, user: stand-ins v2 for the TF edges -> "twinfer?"] NOT FINAL. matched_null_pdf_rule_per_tf.py (PDF direction rule, same settings and seeds as the
# q05hpos TF run) on the 43,733 TF pairs (TFONLY QMAX 0.5 HPOS) + the v2 stand-in pairs (INPAIRS: standins_v2_noh_20261203/standin_pairs_stage1.csv.gz, Stage I,
# h0 > 0 in both genes: 368,247 pairs, 318 TFs). NODRAWS=1: p_dir per pair only; BH / stand-in draws afterwards on the login node.
# Check afterwards: TF pairs must reproduce pdf_rule_per_tf_tfonly_q05hpos p_dir_fw / p_dir_rv (re-pairing RNG does not depend on the pairs).
# FULL: 16 chunks (~26,000 pairs each; the 43,733-pair q05hpos run took 32 min, 6.9 GB) -> pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk{00..15}.csv.gz
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; cd $R
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 FOLDER=matched_null_20261122_newpkg_anycell TFONLY=1 QMAX=0.5 HPOS=1 FAST=1 NODRAWS=1 \
       INPAIRS=$R/analysis_data/hpsc_cross_correlation/standins_v2_noh_20261203/standin_pairs_stage1.csv.gz OUTTAG=_standins_v2 NCHUNK=16 CHUNK=$SLURM_ARRAY_TASK_ID
/usr/bin/time -v /home/gzu5140/.conda/envs/twinfer-code/bin/python -u $R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024/matched_null_pdf_rule_per_tf.py
