#!/bin/bash
# Real-network figures (radars per network, mean-metric radars, directed inferred network of B cell activation) remade on the exact-SSA baseline simulations, with the final scripts (unchanged) pointed at SSA folders.
# Simulations: final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k (simulation_code/simulate_real_networks_rule_model_ssa.py); BEELINE + SPEARMAN: benchmarks/network_benchmarks/to_beeline/submit_ssa_or_beeline.sh
# Results     -> analysis_data/paper_analysis/real_networks/ssa_or_figures/{analysis_data,plot_data,plots}   (the tau-leap final_figure_data / final_plots are not touched)
#   analysis_data/beeline_output/{same_time,cross_12000}/<net>/simrep<k> are links to beeline_ssa_or_{same_t20,cross_t1_20}[_div600]/<net>/simrep<k>_n12000_{all_t20,twin_paired}
# Usage: bash run_ssa_or_figures.sh   (login node; TwINFER scoring ~minutes with 4 workers, skips runs already scored)
set -euo pipefail
PROJECT=/gpfs/projects/b1255/hzhang/TwINFER_KA
CODE=$PROJECT/code/TwINFER
PY=/home/gzu5140/.conda/envs/twinfer-code/bin/python
# SIM=$PROJECT/simulation_data/real_networks_rule_model_ssa_or_12k   # [2026-11-17 replaced: final simulation folder, no links]
SIM=$PROJECT/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k
S=$PROJECT/analysis_data/paper_analysis/real_networks/ssa_or_figures
R=$PROJECT/analysis_data/paper_analysis/real_networks
RN=$CODE/paper_analysis/benchmarks/real_network
export PYTHONPATH="$CODE/package:$CODE" TWINFER_DATA_ROOT=$PROJECT/analysis_data OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $S/analysis_data/beeline_output $S/plot_data $S/plots
for d in same_time cross_12000; do for n in mCAD VSC HSC GSD B_cell_activation EMT Pluripotent; do
  div=""; [ $n = EMT ] && div=_div600
  if [ $d = same_time ]; then src=$R/beeline_ssa_or_same_t20$div/$n; suf=_n12000_all_t20; else src=$R/beeline_ssa_or_cross_t1_20$div/$n; suf=_n12000_twin_paired; fi
  mkdir -p $S/analysis_data/beeline_output/$d/$n
  for k in $(seq 0 9); do ln -sfn $src/simrep${k}$suf $S/analysis_data/beeline_output/$d/$n/simrep$k; done
done; done
$PY -u $RN/analysis_code/run_twinfer.py --simulation_folder $SIM --output $S/analysis_data/twinfer_scores --jobs 4
$PY -u $RN/analysis_code/compute_metrics.py --analysis_data $S/analysis_data --plot_data $S/plot_data --simulation_folder $SIM
$PY -u $RN/analysis_code/compute_metrics_signed.py --analysis_data $S/analysis_data --plot_data $S/plot_data --simulation_folder $SIM
$PY -u $RN/analysis_code/ssa_or_two_time_and_mean_radar.py --analysis $S --plots $S/plots --simulation_folder $SIM
for flag in "" --directed_only --signed; do $PY -u $RN/plot_code/plot_radar_real_networks.py --plot_data $S/plot_data --output $S/plots $flag; done
# $PY -u $RN/plot_code/plot_ground_truth_real.py      [2026-11-15: not needed, the ground truth is the same as tau-leap; inferred networks instead] --simulation_folder $SIM --plot_data $S/plot_data --output $S/plots
# $PY -u $RN/plot_code/plot_ground_truth_50pt.py --simulation_folder $SIM --output $S/plots
# directed inferred network of B cell activation: TwINFER's largest directed margin over the best BEELINE method after Pluripotent (AUPRC x base rate 3.37 vs SPEARMAN 2.23)
$PY -u $RN/plot_code/plot_inferred_network.py --network B_cell_activation --simulation_folder $SIM --analysis_data $S/analysis_data --plot_data $S/plot_data --output $PROJECT/final_plots/benchmarks/real_network --side_margin_pt 14 --panel_gap_pt 22 --best_by topk_f1 --replicate best_f1 --spread_wrong 10 --edge_linewidth 0.25 --node_radius 0.055 --label_font_size 6 --circle_radius 0.36 --clean_names      # sizes of the synthetic inferred-network plot
cp $S/plot_data/real_inferred_network_B_cell_activation.csv $PROJECT/final_figure_data/benchmarks/real_network/plot_data/      # final figure: its plot data next to the other final real-network plot data
# directed inferred network of VSC: next-largest directed margin (3.33 vs GRNBoost2 2.92) and the sparsest network (15 edges, 8 genes)
$PY -u $RN/plot_code/plot_inferred_network.py --network VSC --simulation_folder $SIM --analysis_data $S/analysis_data --plot_data $S/plot_data --output $S/plots --side_margin_pt 8
