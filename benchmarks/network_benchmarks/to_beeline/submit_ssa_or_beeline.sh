#!/bin/bash
# BEELINE benchmark on the exact-SSA baseline simulations (simulate_real_networks_rule_model_ssa.py -> simulation_data/real_networks_rule_model_ssa_or_12k), as SLURM jobs that wait for the simulations:
#   1 BEELINE inputs (7 tasks, one per network), 12,000 clones only (the clone number the final benchmark uses)     after the simulation job      run_build_or_beeline_inputs.sh --sizes 12000
#   2 BEELINE: 12 jobs (same-time and cross-time designs; main methods, GRNBOOST2, GENIE3; six 200 h networks and EMT at 600 h)            after 1     benchmarks/beeline/run_beeline_parallel.sh
# Same inputs, configs (only the folder names differ: tag ssa_or) and resources as the baseline 'or' chain (_archive/real_network_variant_code_20261111/.../submit_or_pipeline.sh).
# Configs and run files of the tag are written by:  OR_TAG=ssa_or python benchmarks/beeline/scripts/generate_or_configs.py   (done 2026-11-15)
# Inputs  -> code/Beeline/inputs/rule_model_ssa_or_{same_t20,cross_t1_20}[_div600]/<net>/simrep<k>_n12000_*/
# Outputs -> analysis_data/paper_analysis/real_networks/beeline_ssa_or_{same_t20,cross_t1_20}[_div600]/<net>/simrep<k>_n12000_*/<METHOD>/rankedEdges.csv ; stage logs in .../real_networks/pipeline_logs
#   3 SPEARMAN baseline (1 job, 140 runs)                                                                       after 1     paper_analysis/benchmarks/run_compute_spearman_baseline_ssa.sh
#     -> .../beeline_ssa_or_<design>[_div600]/<net>/simrep<k>_n12000_*/SPEARMAN/rankedEdges.csv (same layout as the BEELINE methods)
# afterok: a failed stage cancels the stages after it (--kill-on-invalid-dep=yes). Scoring is not part of this chain.
# Usage : bash submit_ssa_or_beeline.sh <simulation job id> [--dry-run]        (--dry-run prints every sbatch command and submits nothing)
set -euo pipefail
SIM=${1:?usage: submit_ssa_or_beeline.sh <simulation job id> [--dry-run]}; DRY=0; [ "${2:-}" = "--dry-run" ] && DRY=1
export TWINFER_CODE_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER TWINFER_PYTHON=/home/gzu5140/.conda/envs/twinfer-code/bin/python
export TWINFER_PROJECT_ROOT=/gpfs/projects/b1255/hzhang/TwINFER_KA TWINFER_BEELINE_PATH=/gpfs/projects/b1255/hzhang/TwINFER_KA/code/Beeline
export TWINFER_DATA_ROOT=$TWINFER_PROJECT_ROOT/analysis_data
export OR_TAG=ssa_or OR_SIM=real_networks_rule_model_ssa_or_12k
NB=$TWINFER_CODE_ROOT/benchmarks/network_benchmarks; BL=$TWINFER_CODE_ROOT/benchmarks/beeline; R=$TWINFER_PROJECT_ROOT/analysis_data/paper_analysis/real_networks
submit() {      # sbatch arguments -> prints the job id (dry run: a placeholder)
  if [ "$DRY" = 1 ]; then local id="J$(echo "$*" | md5sum | cut -c1-4)"; echo "dry-run: sbatch $*   -> $id" >&2; echo "$id"; else sbatch --parsable --export=ALL --kill-on-invalid-dep=yes "$@"; fi
}
if [ "$DRY" = 0 ]; then mkdir -p "$R/pipeline_logs"; for d in same_t20 same_t20_div600 cross_t1_20 cross_t1_20_div600; do mkdir -p "$R/beeline_${OR_TAG}_$d/logs"; done; fi
INP=$(submit --dependency=afterok:$SIM -J ${OR_TAG}_inputs --output="$R/pipeline_logs/%x_%A_%a.out" --error="$R/pipeline_logs/%x_%A_%a.err" "$NB/to_beeline/run_build_or_beeline_inputs.sh" --sizes 12000)
BEE_IDS=""
bee() {         # run-name, output-folder name, cores, memory, workers
  local run=$1 out=$2 cpus=$3 mem=$4 workers=$5
  local id; id=$(submit -A b1042 -p genomics -N 1 --cpus-per-task=$cpus --mem=$mem -t 24:00:00 --dependency=afterok:$INP -J "$run" --output="$R/beeline_${OR_TAG}_$out/logs/beeline_%j.out" "$BL/run_beeline_parallel.sh" "$run" "$workers")
  BEE_IDS="$BEE_IDS $id"
}
for d in same_t20 cross_t1_20; do
  bee ${OR_TAG}_${d}                       $d              16 16G 16      # main methods (PIDC, PPCOR, SCODE, SCSGL, PEARSON), six 200 h networks (60 pieces)
  bee ${OR_TAG}_${d}_grnboost2             $d              16 16G 16
  bee ${OR_TAG}_${d}_genie3                $d               8 40G  1      # GENIE3: one process (it uses ~8 cores and up to 33 GB)
  bee ${OR_TAG}_${d}_div600                ${d}_div600     10 10G 10      # EMT (600 h division, 10 pieces)
  bee ${OR_TAG}_${d}_div600_grnboost2      ${d}_div600     10 10G 10
  bee ${OR_TAG}_${d}_div600_genie3         ${d}_div600      8 40G  1
done
SPR=$(submit --dependency=afterok:$INP -J ${OR_TAG}_spearman --output="$R/pipeline_logs/%x_%j.out" --error="$R/pipeline_logs/%x_%j.err" "$TWINFER_CODE_ROOT/paper_analysis/benchmarks/run_compute_spearman_baseline_ssa.sh" --tag $OR_TAG)
echo "chain: simulations $SIM -> BEELINE inputs $INP -> BEELINE (12 jobs:$BEE_IDS) + SPEARMAN $SPR"
