#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -J hpsc_scode_top50h
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods/logs/%x_%j.out
# [2026-12-02, user: "run a refit for genie3 and scode"] NOT FINAL. SCODE refit on the 2,164 top-50 % heritable genes (same genes as the GRNBoost2 refit, job 4459793), pooled 0 h + 15 h cells,
# clipped DPT; settings as the universe run used in the plots (z 10, nIter 100, 6 repeats in parallel, mean A; unchanged other_methods_scode_niter.sh).
# Input: inputs/scode_ALL_dptclip_top50h (other_methods_scode_dptclip_top50h_inputs.py, run beforehand on the login node).
# Time/memory: the 8,676-gene universe run took 3 h 02 min, 17.8 GB on 6 CPUs; 4x fewer genes here -> expect < 1 h and < 8 GB; 24 GB, 4 h requested.
# Output other_methods/scode/scode_ALL_dptclip_top50h_niter100/{out_1..6, meanA.txt}
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; NB=$R/analysis_data/hpsc_cross_correlation/other_methods
[ -f $NB/scode/scode_ALL_dptclip_top50h_niter100/meanA.txt ] && { echo "already done"; exit 0; }
[ -f $NB/inputs/scode_ALL_dptclip_top50h/expr.tsv ] || { echo "input missing"; exit 1; }
/usr/bin/time -v bash $R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024/other_methods_scode_niter.sh scode_ALL_dptclip_top50h 100
