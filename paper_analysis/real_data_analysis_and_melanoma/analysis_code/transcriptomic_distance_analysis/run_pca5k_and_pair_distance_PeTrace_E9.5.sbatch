#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics-himem
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=640G
#SBATCH -t 08:00:00
#SBATCH --job-name=fig5_distance_petrace
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/transcriptomic_distance_analysis/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/transcriptomic_distance_analysis/logs/%x_%j.err
# Figure 5, PeTrace E9.5 (replicates R1-R3 merged as one sample): PCA over ~1M cells (the merged matrix has > 2^31 non-zeros, hence 640 GB)
# and the sister-pair distances (sister = leaf cells under one parent node of the lineage tree; the h5td `clone` column is not used).
# Usage:  sbatch run_pca5k_and_pair_distance_PeTrace_E9.5.sbatch      Output: analysis_data/transcriptomic_distance_analysis/{pca5k,pair_distance}/PeTrace_E9.5*
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python3
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/analysis_code/transcriptomic_distance_analysis
echo "[$(date)] PeTrace_E9.5: pca5k"; $PY pca5k.py --no-combine PeTrace_E9.5 || exit 1
echo "[$(date)] PeTrace_E9.5: pair_distance"; $PY pair_distance.py --no-combine PeTrace_E9.5 || exit 1
echo "[$(date)] done"
