#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --job-name=fig5_pd_petrace
# Figure 5: PeTrace E9.5 sister-pair distances with the clone(sister group)-balanced choice of pairs, on the existing PCA (pca5k/PeTrace_E9.5_pca5k.npz),
# then the plot data and the plot of the transcriptomic distance figure. (The lineage trees need more memory than the login node allows.)
# Usage: sbatch -o <log folder>/%x_%j.out run_pair_distance_PeTrace_E9.5.sbatch
set -euo pipefail
export TWINFER_PROJECT_ROOT=${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
CODE=$TWINFER_PROJECT_ROOT/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma
cd $CODE/analysis_code/transcriptomic_distance_analysis
$PY pair_distance.py --no-combine PeTrace_E9.5
$PY build_distance_plot_data.py
$PY $CODE/plot_code/plot_transcriptomic_distance.py
echo "[$(date)] done"
