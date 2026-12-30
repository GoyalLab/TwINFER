# Edit for your system; every run_*.sbatch in this folder sources this file (submit from this folder).
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
export PYTHON="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"      # anndata, h5py, numpy, pandas, scipy, numba
PYSCENIC_PYTHON=$TWINFER_PROJECT_ROOT/envs/pyscenic/bin/python                   # arboreto, dask
export BEELINE_R_LIB=$TWINFER_PROJECT_ROOT/envs/beeline/r_lib                       # R library with the package MASS (SCODE)
