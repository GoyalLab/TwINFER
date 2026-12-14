#!/bin/bash
# Rebuild the three conda envs of the BEELINE methods from their exact package lists (same builds as the envs the paper runs used).
#   BEELINE      BLRunner.py, PEARSON, and the R-calling runners (python 3.7; originally: mamba create --file code/Beeline/utils/environment.yml)
#   grnboost310  arboreto: GENIE3, GRNBoost2 (originally: mamba create -c conda-forge -c bioconda python=3.10.15 "numpy<2" "pandas<2.2" "scipy<1.12" scanpy arboreto;
#                dask/distributed 2024.2.1 pinned with pip)
#   scsgl        scSGL (originally: mamba create -c conda-forge -c bioconda python=3.8 r-base=4.1 r-pcapp numba=0.53.1 scipy=1.6.3 pandas=1.2.4 rpy2 numpy=1.20.2 scikit-learn=0.24.1)
# <env>_explicit.txt = `conda list --explicit` of the original env (exact package URLs), <env>_pip.txt = its pip-installed packages (installed with --no-deps).
# PIDC's Julia packages (julia_depot) and the R library of PPCOR/SCODE (r_lib) are plain folders: copy them next to the envs.
# The paths go into the "environment" block of ../beeline_settings*.json (beeline_python, arboreto_python, scsgl_env, julia_depot, r_lib).
# Usage : edit TARGET (and PKGS) below, then  bash build_beeline_envs.sh        Runtime: ~10-20 min (downloads ~1.5 GB). Skips an env that exists.
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
TARGET=$TWINFER_PROJECT_ROOT/envs/beeline           # the envs are created as $TARGET/<env>
PKGS=$TARGET/.conda_pkgs_cache                                       # download cache (can be deleted afterwards)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export CONDA_PKGS_DIRS=$PKGS
mkdir -p "$TARGET" "$PKGS"
for env in BEELINE grnboost310 scsgl; do
  if [ -e "$TARGET/$env" ]; then echo "$env exists: skipped"; continue; fi
  echo "== $env $(date +%T)"
  conda create -y -q -p "$TARGET/$env" --file "$HERE/${env}_explicit.txt"
  if [ -s "$HERE/${env}_pip.txt" ]; then "$TARGET/$env/bin/python" -m pip install -q --no-deps -r "$HERE/${env}_pip.txt"; fi
  test -x "$TARGET/$env/bin/python" || { echo "$env: no python after the build"; exit 1; }
done
echo "done $(date +%T)"
