#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --array=0-8
#SBATCH --job-name=fig5_distance
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/transcriptomic_distance_analysis/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/transcriptomic_distance_analysis/logs/%x_%A_%a.err
# Figure 5 (real_data_analysis_and_melanoma), transcriptomic distance analysis: 5,000-HVG PCA (50 PCs) and clonal / random pair distances
# for ONE dataset per array task (the 9 datasets below; PeTrace E9.5 needs the large-memory job run_pca5k_and_pair_distance_PeTrace_E9.5.sbatch).
# Usage:  mkdir -p <analysis_data>/transcriptomic_distance_analysis/logs; sbatch run_pca5k_and_pair_distance.sbatch
# Output: analysis_data/transcriptomic_distance_analysis/{pca5k,pair_distance}/ ; afterwards run build_distance_plot_data.py and plot_code/plot_transcriptomic_distance.py.
DATASETS=(FM01 FM06 Watermelon_naive hPSC_endo_yscher LARRY CellTag3 DTT_mouse Michaels_T1T2 SpaceBar)
DS=${DATASETS[$SLURM_ARRAY_TASK_ID]}
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python3          # conda activate does not work in batch jobs: call the environment's python directly
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/analysis_code/transcriptomic_distance_analysis
echo "[$(date)] $DS: pca5k"; $PY pca5k.py --no-combine $DS || exit 1
echo "[$(date)] $DS: pair_distance"; $PY pair_distance.py --no-combine $DS || exit 1
echo "[$(date)] $DS: done"
