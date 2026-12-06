#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -J hpsc_standins_variants
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=40
#SBATCH --mem=100G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/logs/%x_%j.out
# [2026-12-03, user: "what if we didn't consider this" (co-variation exclusion / h window) -> "yes"; "why not run the directed script also on the same slurm job?"] NOT FINAL.
# 1. two stand-in variants, one rule switched off each (v2 Stage I matrix reused):
#      nocovary -> standins_v2_noh_20261203_nocovary/ (genes co-varying with the TF allowed); nohgate -> standins_v2_noh_20261203_nohgate/ (no h ratio window, K_t = 30)
# 2. standins_variants_new_pairs.py: their stand-in pairs (Stage I, h > 0) whose (x, y) has no p_dir yet -> standins_variants_pdir_20261203/new_pairs.csv.gz, n_chunks.txt
# 3. TwINFER direction (PDF rule, same settings / seeds as run_pdf_rule_standins_v2_array.sbatch) on the new pairs, NCH chunks, 10 at a time x 4 threads
#    (v2 chunk of ~25,700 pairs: ~20 min, 6.9 GB) -> matched_null_20261122_newpkg_anycell/pdf_rule_per_tf_tfonly_standins_variants/pairs_chunkNN.csv.gz
#    (each chunk also re-scores its share of the 43,733 TF pairs: reproduction check against q05hpos).
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; C=$R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024; PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python
N=$R/analysis_data/hpsc_cross_correlation; LOG=$N/logs/hpsc_standins_variants_${SLURM_JOB_ID}_pdir; mkdir -p $LOG; cd $R
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for V in nocovary nohgate; do
  echo "=== $(date) VARIANT $V"; REUSE=1 MATRIX=$N/standins_v2_noh_20261203/stage1_matrix.npz VARIANT=$V /usr/bin/time -v $PY -u $C/standins_v2_noh_build.py
done
echo "=== $(date) new pairs"; $PY -u $C/standins_variants_new_pairs.py
NCH=$(cat $N/standins_variants_pdir_20261203/n_chunks.txt); echo "=== $(date) p_dir: $NCH chunks, 10 in parallel (logs in $LOG)"
export FOLDER=matched_null_20261122_newpkg_anycell TFONLY=1 QMAX=0.5 HPOS=1 FAST=1 NODRAWS=1 INPAIRS=$N/standins_variants_pdir_20261203/new_pairs.csv.gz OUTTAG=_standins_variants NCHUNK=$NCH
seq 0 $((NCH - 1)) | xargs -P 10 -I{} bash -c "CHUNK={} /usr/bin/time -v $PY -u $C/matched_null_pdf_rule_per_tf.py > $LOG/chunk{}.out 2>&1 || echo 'chunk {} FAILED'"
n=$(ls $N/matched_null_20261122_newpkg_anycell/pdf_rule_per_tf_tfonly_standins_variants/pairs_chunk*.csv.gz | wc -l); echo "=== $(date) chunks written: $n of $NCH"; [ "$n" -eq "$NCH" ]
