#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -J hpsc_pdf_si_noh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH --array=0-23
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/logs/%x_%A_%a.out
# [2026-12-02, user: "do a stand-in for twinfer with no h-filter"] NOT FINAL. matched_null_pdf_rule_per_tf.py (PDF direction rule, same settings and seeds as the
# q05hpos TF run 2026-11-26) on the TF pairs AND their matched stand-in pairs with NO heritability filter: Stage I, h > 0 in both genes (k = C_0h / h undefined at 0),
# stand-ins = cand_hq0.1 | cand_hq0.05 of the matched null (30 candidates per TF, matched on expression / detection / change). 728,312 pairs (43,733 TF + 684,579 stand-in).
# NCHUNK=24: TFs split greedily by pair count, ~30,300 pairs per task (max 418 x genes, 2,062 y genes; the 43,733-pair q05hpos run took 32 min, 6.9 GB).
# NODRAWS=1: p_dir per pair only (no BH, no per-TF draws). Check afterwards: TF pairs must reproduce pdf_rule_per_tf_tfonly_q05hpos p_dir_fw / p_dir_rv.
# Output matched_null_20261122_newpkg_anycell/pdf_rule_per_tf_standins_nohfilt/pairs_chunk{00..23}.csv.gz
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; cd $R
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 FOLDER=matched_null_20261122_newpkg_anycell NOHFILT=1 NODRAWS=1 FAST=1 OUTTAG=_standins_nohfilt NCHUNK=24 CHUNK=$SLURM_ARRAY_TASK_ID
/usr/bin/time -v /home/gzu5140/.conda/envs/twinfer-code/bin/python -u $R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024/matched_null_pdf_rule_per_tf.py
