#!/bin/bash
# [COPY of other_methods_scode.sh, only the OUT line differs] SCODE (BEELINE's copy, Algorithms/SCODE/SCODE_src) on the genes TwINFER tested in the endo2 direction pipeline. NOT FINAL.
# Inputs: direction_pipeline/other_methods/inputs/scode_<run>_<time>/{expr.tsv, time.tsv} (other_methods_prepare_inputs.py).
# BEELINE settings: z = 10, nIter = 1000, nRep = 6 (config-files/config.yaml); the 6 repeats run in parallel, then averageA.R (mean A).
# A (genes x genes, order of genes.txt) models dx/dt = A x: A[i, j] = effect of gene j on gene i.
# usage: other_methods_scode.sh <input dir name, e.g. scode_T0_dpt> [nIter]
# Output: direction_pipeline/other_methods/scode/<name>/{out_1..6, meanA.txt}
set -euo pipefail
NAME=$1; NITER=${2:-1000}; NREP=6; Z=10
R=/gpfs/projects/b1255/hzhang/TwINFER_KA; SRC=$R/code/Beeline/Algorithms/SCODE/SCODE_src; RLIB=$R/code/Beeline/r_lib
# IN=$R/analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline/other_methods/inputs/$NAME   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
# OUT=$R/analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline/other_methods/scode/$NAME$([ "$NITER" != 1000 ] && echo _test || true)
IN=$R/analysis_data/hpsc_cross_correlation/other_methods/inputs/$NAME
# OUT=$R/analysis_data/hpsc_cross_correlation/other_methods/scode/$NAME$([ "$NITER" != 1000 ] && echo _test || true)
OUT=$R/analysis_data/hpsc_cross_correlation/other_methods/scode/${NAME}$([ "$NITER" != 1000 ] && echo _niter$NITER || true)   # [2026-11-25 copy of other_methods_scode.sh: a REAL run with nIter != 1000 is named _niter<N>, not _test]
mkdir -p $OUT
module load R/4.2.3
NG=$(head -1 $IN/expr.tsv | awk -F'\t' '{print NF}' >/dev/null; wc -l < $IN/expr.tsv); NC=$(head -1 $IN/expr.tsv | awk -F'\t' '{print NF}')
echo "$NAME genes $NG cells $NC z $Z nIter $NITER nRep $NREP"
cd $SRC
seq 1 $NREP | xargs -P $NREP -I{} env R_LIBS_USER=$RLIB Rscript SCODE.R $IN/expr.tsv $IN/time.tsv $OUT/out_{} $NG $Z $NC $NITER
R_LIBS_USER=$RLIB Rscript averageA.R $OUT $NREP
echo "done: $OUT/meanA.txt"
