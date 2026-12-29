#!/bin/bash
# Tables and figures of the real-network benchmark, from the finished TwINFER scores (run_twinfer.py), the results of the other
# methods (../../beeline/run_other_methods.py) and the co-expression baseline (../../analysis_code/compute_spearman_baseline.py).
#   A   metrics, radar plots, ground-truth networks, inferred network of the B cell simulation
#   B   scenarios and the figure of correlated pairs without an edge
# Example : source env.sh; bash run_real_network_finals.sh A
: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
set -euo pipefail
STAGE=${1:?A or B}
PROJECT=$TWINFER_PROJECT_ROOT
CODE="${TWINFER_CODE_ROOT:-$PROJECT/code/TwINFER}"        # the repository (set by env.sh)
PY="${TWINFER_PYTHON:?export TWINFER_PYTHON (or source env.sh) first}"
FIG=$PROJECT/final_figure_data/benchmarks/real_network
B=$CODE/paper_analysis/benchmarks
RN=$B/real_network
export PYTHONPATH="$CODE/package:$CODE" TWINFER_DATA_ROOT=$PROJECT/analysis_data OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $FIG/analysis_data $FIG/plot_data $PROJECT/final_plots/benchmarks/real_network

if [ $STAGE = A ]; then
  $PY -u $RN/analysis_code/compute_metrics.py
  $PY -u $RN/analysis_code/compute_metrics_signed.py
  $PY -u $B/analysis_code/compute_metrics_undirected_two_time.py --set real
  $PY -u $B/plot_code/plot_radar_metric_means.py --set real_network --variant one_and_two_time --synthetic_plot_data $PROJECT/final_figure_data/benchmarks/synthetic_network/plot_data_12k_clones
  $PY -u $B/plot_code/plot_radar_metric_means.py --set real_network --variant two_time --synthetic_plot_data $PROJECT/final_figure_data/benchmarks/synthetic_network/plot_data_12k_clones
  for flag in "" --directed_only --signed; do $PY -u $RN/plot_code/plot_radar_real_networks.py $flag; done
  $PY -u $RN/plot_code/plot_ground_truth_real.py
  $PY -u $RN/plot_code/plot_ground_truth_small.py --size_pt 50
  $PY -u $RN/plot_code/plot_ground_truth_small.py --size_pt 60
  $PY -u $RN/plot_code/plot_inferred_network.py --network B_cell_activation --side_margin_pt 14 --panel_gap_pt 22 --best_by topk_f1 --replicate best_f1 --spread_wrong 10 --edge_linewidth 0.25 --node_radius 0.055 --label_font_size 6 --circle_radius 0.36 --clean_names
fi

if [ $STAGE = B ]; then
  $PY -u $B/analysis_code/pair_scenarios.py --set real
  $PY -u $B/analysis_code/nonedge_correlated_pairs.py --set real --one_per_clone
  $PY -u $B/plot_code/plot_nonedge_and_direction.py --sets real --synthetic_plot_data $PROJECT/final_figure_data/benchmarks/synthetic_network/plot_data_12k_clones
fi
