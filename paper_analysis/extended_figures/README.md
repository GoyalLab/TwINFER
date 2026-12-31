# extended_figures

One folder per extended figure. Each has `simulation_code/` (if the figure needs its own simulation), `analysis_code/` (scores the simulations or real data) and `plot_code/` (draws the plot and saves the plotted values); the README of a folder lists inputs, outputs and usage taken from the script headers.

| Folder | Figure |
|---|---|
| [`binomial_division/`](binomial_division/README.md) | Perfect vs binomial division: z-scores of the four heterogeneity_vs_regulation scenarios (extended figure: binomial_division). |
| [`capture_thinning/`](capture_thinning/README.md) | Distribution plots: how the z-scores of the simulations shift under capture thinning and a cell-level capture factor. |
| [`comparison_fan_in/`](comparison_fan_in/README.md) | Box plots across motifs (regulated mutual, fan-in, feed-forward, fan-out) and two-gene networks: rho_dag, z_rho_dag_minus_rho_s, z_rho_Delta. |
| [`drift_simulation/`](drift_simulation/README.md) | Drift simulation (k_on ramp) extended figure: state trajectories (mean +- SD) and the z-scores of the drift replicates. |
| [`dropout/`](dropout/README.md) | Dropout (Chan et al. / BEELINE procedure) on the heterogeneity_vs_regulation and causal_direction_inference simulations: z-scores after inducing dropouts. |
| [`effect_time_cross_correlation/`](effect_time_cross_correlation/README.md) | Triangle heatmaps of the twin cross-correlation for every pair of measurement times t1 < t2 (extended figure: effect_time_cross_correlation). |
| [`effect_time_twin_correlation/`](effect_time_twin_correlation/README.md) | Twin correlations rho, rho_s and rho_Delta against the measurement time after division, for X, Y; X -> Y; X, Y with two states (extended figure: effect_time_twin_correlation). |
| [`null_distribution_plots/`](null_distribution_plots/README.md) | Histograms of the shuffle nulls with the analytical null curve and the observed value (extended figure: null distributions). |
| [`size_effect/`](size_effect/README.md) | Effect of the number of cross clones on the twin cross-correlation z-scores of the six causal_direction_inference scenarios, and of the number of twin pairs on the heterogeneity_vs_regulation z-scores (extended figure: size effect). |
| [`varying_top_k_hesc/`](varying_top_k_hesc/README.md) | Direction of the top-K calls of GRNBoost2, GENIE3 and SCODE in the hESC endoderm data for varying K, with TwINFER's 22 calls as reference. |
