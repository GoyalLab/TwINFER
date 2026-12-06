#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH -t 12:00:00
#SBATCH --job-name=fig5_decomp
#SBATCH --output=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/covariance_decomposition/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/projects/b1255/hzhang/TwINFER_KA/final_figure_data/real_data_analysis_and_melanoma/analysis_data/covariance_decomposition/logs/%x_%A_%a.err
# Figure 5 (real_data_analysis_and_melanoma), covariance decomposition: ONE unit per array task (task k = row k+1 of input_folder/units.csv, 30 units = --array=0-29).
# Before this job: python download_chipatlas_targets.py --unit <unit> for every unit with candidate_mode = chipatlas (needs internet; run on a login node).
# Usage (examples):  sbatch --array=0-29 run_covariance_decomposition.sbatch              all units
#                    sbatch --array=0,1,17-18 --mem=64G run_covariance_decomposition.sbatch   a subset (FM01, FM06, SpaceBar-sized units need far less memory)
# Output: analysis_data/covariance_decomposition/<unit>/{pairs.csv.gz, summary.json}
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python3          # conda activate does not work in batch jobs: call the environment's python directly
cd $TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/analysis_code/covariance_decomposition
UNIT=$($PY -c "import pandas as pd; print(pd.read_csv('$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/input_folder/units.csv').unit[$SLURM_ARRAY_TASK_ID])")
echo "[$(date)] unit $UNIT"
$PY run_covariance_decomposition.py --unit "$UNIT" || exit 1
echo "[$(date)] done"
