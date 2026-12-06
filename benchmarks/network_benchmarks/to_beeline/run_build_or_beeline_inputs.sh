#!/bin/bash
# Launcher: build_or_beeline_inputs.py, one task per network (array 0-6: mCAD VSC HSC GSD B_cell_activation Pluripotent EMT), 10 replicates x 5 clone numbers x 2 designs each; EMT uses the 600 h division (--suffix _div600), the others 200 h.
# The set is chosen by the environment: OR_TAG (names the BEELINE input folders rule_model_<TAG>_*) and OR_SIM (simulation folder under simulation_data/). Baseline: OR_TAG=or OR_SIM=real_networks_rule_model_or_12k.
# Normally submitted by submit_or_pipeline.sh. Manual use: OR_TAG=or_b066 OR_SIM=real_networks_rule_model_or_b066_12k TWINFER_CODE_ROOT=... TWINFER_PYTHON=... sbatch --export=ALL run_build_or_beeline_inputs.sh
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB
#SBATCH --time=04:00:00
#SBATCH --array=0-6
#SBATCH --job-name=or_inputs
#SBATCH --output=/projects/b1255/hzhang/TwINFER_KA/analysis_data/paper_analysis/real_networks/pipeline_logs/%x_%A_%a.out
#SBATCH --error=/projects/b1255/hzhang/TwINFER_KA/analysis_data/paper_analysis/real_networks/pipeline_logs/%x_%A_%a.err
set -euo pipefail
: "${TWINFER_CODE_ROOT:?set TWINFER_CODE_ROOT (see Usage)}"
: "${TWINFER_PYTHON:?set TWINFER_PYTHON (see Usage)}"
: "${OR_TAG:?set OR_TAG}"; : "${OR_SIM:?set OR_SIM}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${TWINFER_CODE_ROOT}:${TWINFER_CODE_ROOT}/package${PYTHONPATH:+:$PYTHONPATH}"
NETS=(mCAD VSC HSC GSD B_cell_activation Pluripotent EMT)
NET=${NETS[${SLURM_ARRAY_TASK_ID:-0}]}
EXTRA=(); [ "$NET" = EMT ] && EXTRA=(--division 600 --suffix _div600)
"${TWINFER_PYTHON}" -u "${TWINFER_CODE_ROOT}/benchmarks/network_benchmarks/to_beeline/build_or_beeline_inputs.py" "$NET" "${EXTRA[@]}" "$@"
