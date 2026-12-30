#!/bin/bash
# SCODE on the upper-half heritable genes (inputs of refit_inputs.py) or, with DATASET=all_genes, on all genes (all_gene_inputs.py --scode).
# Protocol of the SCODE authors (scode_fits.py): z = 4, 100 iterations, 100 seeded fits, mean A of the 50 fits with the smallest error on 1,000 held-out cells.
# A[i, j] = effect of gene j on gene i, gene order of inputs/scode/genes.txt.
# Usage: source cluster_settings.sh; [DATASET=all_genes] bash run_scode.sh split | fit [task] [number of tasks] | average      Requires R with the package MASS.
set -eo pipefail
STEP=${1:?split, fit or average}; DATASET=${DATASET:-refit}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 R_LIBS_USER=${BEELINE_R_LIB:?source cluster_settings.sh first}
command -v Rscript >/dev/null || module load R/4.2.3
cd "$(dirname "${BASH_SOURCE[0]}")"
"${PYTHON:?source cluster_settings.sh first}" -u scode_fits.py "$STEP" --dataset "$DATASET" --task "${2:-0}" --tasks "${3:-1}"
