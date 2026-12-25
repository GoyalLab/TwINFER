# Edit for your system; every run_*.sbatch in this folder sources this file (submit from this folder).
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
PYTHON="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"      # anndata, h5py, numpy, pandas, scipy, numba
PYSCENIC_PYTHON=$TWINFER_PROJECT_ROOT/envs/pyscenic/bin/python                   # arboreto, dask
export BEELINE=$TWINFER_PROJECT_ROOT/code/Beeline                                # SCODE and its R library
