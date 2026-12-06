#!/bin/bash
# SCODE on the upper-half heritable genes (inputs of refit_inputs.py) or, with DATASET=all_genes, on all genes (all_gene_inputs.py --scode): z = 10, 100 iterations, 6 repeats in parallel, mean of A.
# A[i, j] = effect of gene j on gene i, gene order of inputs/scode/genes.txt.
# Seeded: repeat i runs with set.seed(SEED + i) (the seeded SCODE.R of paper_analysis/benchmarks/beeline), so a rerun gives the same A.
# Usage: TWINFER_PROJECT_ROOT=... BEELINE=/path/to/Beeline bash run_scode.sh [iterations] [output folder]      Requires R and Beeline's SCODE and R library.
set -euo pipefail
NITER=${1:-100}; NREP=6; Z=10
SEED=${SEED:-0}      # 0 = the fit used in the figures; extra fits (10, 20, ...) go to <output>_seed<SEED> and give the spread between random starts
SRC=$(cd $(dirname ${BASH_SOURCE[0]})/../../../benchmarks/beeline/beeline_core/Algorithms/SCODE/SCODE_src && pwd)
R=${TWINFER_PROJECT_ROOT:?set TWINFER_PROJECT_ROOT}; BEELINE=${BEELINE:-$R/code/Beeline}
DATASET=${DATASET:-refit}
IN=$R/final_figure_data/hpsc_data_analysis/analysis_data/inference/$DATASET/inputs/scode
OUT=${2:-$R/final_figure_data/hpsc_data_analysis/analysis_data/inference/$DATASET/scode$([ $SEED = 0 ] || echo _seed$SEED)}
mkdir -p $OUT
command -v module >/dev/null && module load R/4.2.3
NG=$(wc -l < $IN/expr.tsv); NC=$(head -1 $IN/expr.tsv | awk -F'\t' '{print NF}')
echo "genes $NG cells $NC z $Z iterations $NITER repeats $NREP seed $SEED"
# cd $BEELINE/Algorithms/SCODE/SCODE_src   # [2026-12-04 replaced: unseeded SCODE.R -> seeded copy in the repository]
cd $SRC
seq 1 $NREP | xargs -P $NREP -I{} bash -c "R_LIBS_USER=$BEELINE/r_lib Rscript SCODE.R $IN/expr.tsv $IN/time.tsv $OUT/out_{} $NG $Z $NC $NITER \$(($SEED + {}))"
R_LIBS_USER=$BEELINE/r_lib Rscript averageA.R $OUT $NREP
echo "done: $OUT/meanA.txt"
