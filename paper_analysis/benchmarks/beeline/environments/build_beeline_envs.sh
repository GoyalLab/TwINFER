#!/bin/bash
# Build the three conda environments of the other methods from their exact package lists.
#   BEELINE       run_other_methods.py, BLRunner.py and the runners that call R or Julia
#   grnboost310   arboreto (GENIE3, GRNBoost2) and scikit-learn (GENIE3 with jitter)
#   scsgl         scSGL
# <env>_explicit.txt = exact conda packages, <env>_pip.txt = pip packages. An environment that exists is skipped.
# Not included: the Julia package of PIDC (NetworkInference 0.1.0, folder julia_depot) and the R packages of PPCOR and SCODE
# (ppcor 1.1 and MASS, folder r_lib); install them with Julia and R.
# Put the paths into the "environment" block of ../settings.json.
# Example : source env.sh; bash build_beeline_envs.sh    (10 to 20 min, downloads about 1.5 GB)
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
