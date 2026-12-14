# benchmarks

TwINFER against other network-inference methods (BEELINE methods, SPEARMAN co-expression) on simulated networks with a known ground truth.

| Folder | Contents |
|---|---|
| `synthetic_network/` | six-gene random, cycle / chain / autoregulation and pure-cycle networks: simulation, TwINFER and BEELINE runs, metrics, plots |
| `real_network/` | seven published networks (rule model, exact SSA): simulation, TwINFER and BEELINE runs, metrics, plots |
| `state_and_scenario/` | `analysis_code/`: gene-state and scenario classification of the benchmark gene pairs; its pair-group tables are the input of the non-edge correlated plots |
| `beeline/` | `run_beeline.py` (settings `beeline_settings*.json`, SLURM script `run_beeline.sbatch`) runs the BEELINE methods for both sets; `beeline_core/` is the BEELINE copy it uses; `environments/` holds the pip/conda package lists and `build_beeline_envs.sh` that build the Python environments the BEELINE methods run in |
| `analysis_code/` | analyses shared by both sets: two-time metrics (`compute_metrics_undirected_two_time.py`, `compute_two_time_pair_stats.py`), SPEARMAN baseline (`compute_spearman_baseline*.py`, `run_compute_spearman_baseline_ssa.sh`), correlated non-edge pairs (`nonedge_correlated_*.py`), signed scoring (`signed_scoring.py`) |
| `plot_code/` | `benchmark_plots.py` (helpers shared by the synthetic and real network plots: `top_k`, `f1_of`, `radar_select`, `cross_only`; imported as `paper_analysis.benchmarks.plot_code.benchmark_plots`); plots shared by both sets: mean radar (`plot_radar_metric_means.py`), correlated non-edge and direction plots (`plot_nonedge_*.py`, `plot_directed_errors_by_pair_type.py`) |

There is no shared simulation code at this level: the simulations of each set are in `synthetic_network/simulation_code/` and `real_network/simulation_code/`.
