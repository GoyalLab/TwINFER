#!/bin/bash
#SBATCH -A p32655
#SBATCH -p short
#SBATCH -J hpsc_genie3_top50h
#SBATCH --array=0-19
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods/logs/%x_%A_%a.out
# [2026-12-02, user: "run a refit for genie3 and scode"] NOT FINAL. GENIE3 refit on the 2,164 top-50 % heritable genes (same genes and cells as the GRNBoost2 refit, job 4459793:
# inputs/genes_top50h_noh_stage1.txt, pooled expr_ALL.npz). Unchanged other_methods_arboreto.py genie3 (RF, 1,000 trees, max_features sqrt, seed 666); every gene regulator and target.
# Split by target: task i fits targets genes[i::20] (~108 targets). Time: the universe fit took ~3.1 h for 145 targets at 8,676 genes on 16 CPUs (~20 CPU-min per target);
# sqrt(2164/8676) = 0.5 -> ~10 CPU-min per target -> ~70 min per task (estimate); 4 h limit. Memory: universe tasks peaked at 2.0 GB.
# A task whose part file exists is skipped. Combine afterwards: other_methods_genie3_combine_parts_top50h.py.
# Output other_methods/fit_top50h_noh_stage1/genie3/importance_ALL_top50h_noh_stage1_part<i>of20.npz
set -euo pipefail
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; C=$R/code/TwINFER/real_data_scripts/hPSC_2timepoint_endo_20261024; NB=$R/analysis_data/hpsc_cross_correlation/other_methods; cd $R
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
I=$SLURM_ARRAY_TASK_ID; O=$NB/fit_top50h_noh_stage1
[ -f $O/genie3/importance_ALL_top50h_noh_stage1_part${I}of20.npz ] && { echo "part $I already fitted"; exit 0; }
GENES=$NB/inputs/genes_top50h_noh_stage1.txt OMOUT=$O TSPLIT=$I,20 NWORKERS=16 /usr/bin/time -v $R/envs/pyscenic/bin/python -u $C/other_methods_arboreto.py genie3 ALL
