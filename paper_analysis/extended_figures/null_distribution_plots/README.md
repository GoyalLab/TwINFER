# extended_figures / null_distribution_plots

## Code

| Script | Does |
|---|---|
| `analysis_code/shuffle_nulls.py` | Shuffle nulls of the five TwINFER correlations, next to the analytical null SD of each (extended figure: null distributions). |
| `plot_code/plot_null_distributions.py` | Histograms of the shuffle nulls with the analytical null curve and the observed value (extended figure: null distributions). |

## plot_null_distributions.py

**Produces**

```
final_plots/extended_figures/null_distribution_plots/null_distribution_<metric>.pdf, one per metric
(rho, rho_s, rho_Delta, rho_cross_xy = X(t1)->Y(t2), rho_cross_yx = Y(t1)->X(t2)), one 105.6 pt panel per scenario:
rho / rho_s / rho_Delta: the four Figure 2 scenarios (X, Y | X -> Y | X -> Y, 2 states | X, Y, 2 states; 431.4 pt row);
rho_cross: the three Figure 3 scenarios (X, Y | X -> Y | X -| Y; 322.8 pt row). X = gene 1, Y = gene 2 (labels X / Y).
Above each panel a framed legend: scenario, observed value, threshold, analytical z and shuffle z.
```

**Input**

```
final_figure_data/extended_figures/null_distribution_plots/analysis_data/{null_shuffle_draws.csv, null_summary.csv}
(made by analysis_code/shuffle_nulls.py). No analysis is done here beyond binning the draws.
```

**Plot data**

```
final_figure_data/extended_figures/null_distribution_plots/plot_data/
null_histogram_plot_data.csv  scenario, statistic, bin_left, bin_right, count
null_curve_plot_data.csv      scenario, statistic, x, expected_count
null_lines_plot_data.csv      scenario, statistic, replicate, observed, z_analytical, z_shuffle, sigma, null_mean, null_sd, threshold_z,
threshold_low, threshold_high,
n_shuffles, bin_width, sd_ratio (shuffle SD / sigma)
```

* **Usage**: python plot_null_distributions.py

## Run

```bash
source env.sh                                 # from the repository root
N=paper_analysis/extended_figures/null_distribution_plots
# 1. shuffle nulls: edit analysis_code/null_settings.json first (about 5-10 min on 3 cores)
python $N/analysis_code/shuffle_nulls.py
# 2. plots
python $N/plot_code/plot_null_distributions.py
```
