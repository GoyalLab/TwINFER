#!/bin/bash
# Final real-network figures and plot data (final_plots/benchmarks/real_network, final_figure_data/benchmarks/real_network/{analysis_data,plot_data}),
# made with the final scripts (unchanged, default paths) on the exact-SSA baseline simulations.
#   simulation_data/real_networks_rule_model_12k is a link to real_networks_rule_model_ssa_or_12k (since 2026-11-16; tau-leap: real_networks_rule_model_tauleap_12k,
#   its finals: _archive/real_network_tauleap_finals_20261116).
#   BEELINE on SSA: analysis_code/build_beeline_inputs.py, then paper_analysis/benchmarks/beeline/run_beeline.py (tasks 18-23); SPEARMAN: paper_analysis/benchmarks/run_compute_spearman_baseline_ssa.sh; TwINFER scores on SSA: run_ssa_or_figures.sh (same run_twinfer.py).
# Usage: bash run_real_network_finals.sh A|B   (A: metrics, radars, ground truth, inferred networks;  B: two-time pair stats, non-edge, states and scenarios)
# Scripts without a --set option (plot_nonedge_*, nonedge_correlated_pooled.py, plot_radar_metric_means.py both variants) also redraw the synthetic set from its unchanged data.
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
set -euo pipefail
STAGE=${1:?A or B}
PROJECT=$TWINFER_PROJECT_ROOT
CODE=$PROJECT/code/TwINFER
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
FIG=$PROJECT/final_figure_data/benchmarks/real_network
R=$PROJECT/analysis_data/paper_analysis/real_networks
S=$R/ssa_or_figures
B=$CODE/paper_analysis/benchmarks
RN=$B/real_network
ST=$B/state_and_scenario
AP=$CODE/paper_analysis/benchmarks/real_network/analysis_code
NETS="mCAD VSC HSC GSD B_cell_activation EMT Pluripotent"
export PYTHONPATH="$CODE/package:$CODE" TWINFER_DATA_ROOT=$PROJECT/analysis_data OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $FIG/analysis_data $FIG/plot_data $PROJECT/final_plots/benchmarks/real_network

if [ $STAGE = A ]; then
  # BEELINE + SPEARMAN rankedEdges.csv (only that file per method, as in the final layout) and the TwINFER scores of the SSA runs
  for d in same_time cross_12000; do for n in $NETS; do
    div=""; [ $n = EMT ] && div=_div600
    if [ $d = same_time ]; then src=$R/beeline_ssa_or_same_t20$div/$n; suf=_n12000_all_t20; else src=$R/beeline_ssa_or_cross_t1_20$div/$n; suf=_n12000_twin_paired; fi
    for k in $(seq 0 9); do for m in GENIE3 GRNBOOST2 PEARSON PIDC PPCOR SCODE SCSGL SPEARMAN; do
      mkdir -p $FIG/analysis_data/beeline_output/$d/$n/simrep$k/$m
      cp -n $src/simrep${k}$suf/$m/rankedEdges.csv $FIG/analysis_data/beeline_output/$d/$n/simrep$k/$m/
    done; done
  done; done
  cp -rn $S/analysis_data/twinfer_scores $FIG/analysis_data/
  $PY -u $RN/analysis_code/compute_metrics.py
  $PY -u $RN/analysis_code/compute_metrics_signed.py
  $PY -u $B/analysis_code/compute_metrics_undirected_two_time.py --set real
  $PY -u $B/plot_code/plot_radar_metric_means.py --set real_network --variant one_and_two_time
  $PY -u $B/plot_code/plot_radar_metric_means.py --set real_network --variant two_time
  for flag in "" --directed_only --signed; do $PY -u $RN/plot_code/plot_radar_real_networks.py $flag; done
  $PY -u $RN/plot_code/plot_ground_truth_real.py
  $PY -u $RN/plot_code/plot_ground_truth_50pt.py --size_pt 50
  $PY -u $RN/plot_code/plot_ground_truth_50pt.py --size_pt 60
  # B cell: sizes of the synthetic inferred-network plot, labels of Singh 2005 Fig 3
  $PY -u $RN/plot_code/plot_inferred_network.py --network B_cell_activation --side_margin_pt 14 --panel_gap_pt 22 --best_by topk_f1 --replicate best_f1 --spread_wrong 10 --edge_linewidth 0.25 --node_radius 0.055 --label_font_size 6 --circle_radius 0.36 --clean_names
fi

if [ $STAGE = B ]; then
  $PY -u $B/analysis_code/compute_two_time_pair_stats.py --set real --jobs 4
  # $PY -u $B/analysis_code/nonedge_correlated_pairs.py --set real
  # $PY -u $B/analysis_code/nonedge_correlated_pairs.py --set real --one_per_clone
  # $PY -u $B/analysis_code/nonedge_correlated_pooled.py
  for t in 20 48; do
    $PY -u $ST/analysis_code/classify_states_and_scenarios.py --kind real --n_clones 12000 --time $t --jobs 4
    $PY -u $ST/analysis_code/classify_states_and_scenarios.py --kind real --n_clones 12000 --time $t --combine
  done
  $PY -u $ST/analysis_code/classify_pair_motifs.py --kind real --label n12000
  $PY -u $B/analysis_code/nonedge_correlated_pairs_ssa.py --set real
  $PY -u $B/analysis_code/nonedge_correlated_pairs_ssa.py --set real --one_per_clone
  $PY -u $B/analysis_code/nonedge_correlated_pooled.py
  $PY -u $B/analysis_code/nonedge_correlated_pooled.py --one_per_clone
  # model-only (rules, no simulations): stable states and slow modes; then the linear-noise excess correlation (reads the twins)
  # non-edge plots; plot_nonedge_correlated_paths.py after _counts.py: its counts / precision-recall PDFs are the final ones
  for s in bars counts paths by_replicate directed; do $PY -u $B/plot_code/plot_nonedge_correlated_$s.py; done
  rm -f $PROJECT/final_plots/benchmarks/real_network/nonedge_correlated/real_nonedge_correlated_bars.pdf      # superseded 2026-11-12 (_archive/nonedge_correlated_superseded_20261112); only its csv is final
  $PY -u $B/plot_code/plot_directed_errors_by_pair_type.py
  for s in "" _230pt _300pt_45deg _250pt_45deg; do $PY -u $B/plot_code/plot_nonedge_and_direction$s.py; done   # + _250pt_45deg
fi
