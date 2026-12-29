# benchmarks

TwINFER against other network-inference methods and co-expression on simulated networks with a known ground truth.

| Folder | Contents |
|---|---|
| `synthetic_network/` | six-gene random, cycle / chain / autoregulation and pure-cycle networks: simulation, TwINFER and BEELINE runs, metrics, plots |
| `real_network/` | seven published networks (rule model, exact SSA): simulation, TwINFER and BEELINE runs, metrics, plots |
| `beeline/` | the other network-inference methods: `run_other_methods.py`, its settings, our adapted copy of BEELINE and the software environments |
| `analysis_code/` | analyses shared by both sets: two-time metrics (`compute_metrics_undirected_two_time.py`), Spearman baseline (`compute_spearman_baseline.py`), TwINFER scenario of every pair (`pair_scenarios.py`), co-expressed pairs without a true edge (`nonedge_correlated_pairs.py`), signed scoring (`signed_scoring.py`) |
| `plot_code/` | plots shared by both sets: mean radar (`plot_radar_metric_means.py`), co-expressed pairs and direction (`plot_nonedge_and_direction.py`), and helpers (`benchmark_plots.py`) |

There is no shared simulation code at this level: the simulations of each set are in `synthetic_network/simulation_code/` and `real_network/simulation_code/`.
