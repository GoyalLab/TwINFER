# extended_figures / null_distribution_plots

## Code

| Script | Does |
|---|---|
| `analysis_code/shuffle_nulls.py` | Numerical nulls of the five TwINFER correlations, next to the analytical null SD of each (extended figure: null distributions). |
| `plot_code/plot_null_distributions.py` | Histograms of the numerical nulls with the analytical null curve and the observed value (extended figure: null distributions). |

## Numerical nulls

Each draw uses the observed data. The analytical SD is used for comparison only.

| Statistic | Resampling unit |
|---|---|
| `rho` | Permute intact Y pairs among X pairs, preserving sister order. |
| `rho_s` | Resample N intact (X, Y) twin pairs with replacement using fitted probabilities, then recompute pooled midranks. |
| `rho_Delta` | Swap the two Y values independently within each pair with probability 1/2. |
| `rho_cross_xy`, `rho_cross_yx` | Permute late clone measurements against early ones in the cross group. |

The default `twin_statistics.rho_s_null` is `"constrained_bootstrap"`. Fitting sets the weighted shared correlation to zero
and retains the observed within-cell correlation and both raw sister correlations. These constraints apply to the
**fitted distribution**, so the correlations fluctuate across draws. The exponential weights use standardized
pair contributions to those four statistics. Least squares recomputes the weighted midranks at each step.
Each sister receives half of its pair's mass. The method is specific to complete pairs and does not assume
Gaussian fourth moments. Its variance can differ from the analytical approximation.

If the maximum absolute constraint error exceeds 1e-8, the constraints violate the covariance bound, or ranks
are undefined, the run stops with an error. Check the input pair and scenario. Setting `rho_s_null` to
`"pair_permutation"` explicitly reproduces the older diagnostic, which also disrupts within-cell correlation.
Other statistics retain their original random streams. The fast default inference API is unchanged.

The summary records `null_method` for each statistic. For a fitted bootstrap it includes `constraint_error`,
`weight_ess` (1 / sum of squared probabilities) and `max_pair_probability`. The historical `z_shuffle`
column scores the raw statistic. For rho_s, the `z_rho_s_analytical` column gives the package score and `z_rho_s_numerical` applies the sign of the observed
within-cell correlation as in the package.

## Quick check with the included mRNA sample

Run from the repository root after installing the package, or set `PYTHONPATH=package`.

```python
from pathlib import Path
import pandas as pd
from twinfer.inference.covariance_decomposition_z_scores import sister_arrays
from twinfer.inference.shared_null import bootstrap_rho_s

table = pd.read_csv(next(Path("simulation_example_output_data").glob("*A_to_B*.csv")))
genes = ["gene_1_mRNA", "gene_2_mRNA"]
_, pairs = sister_arrays(table, genes, time_step=20)
draws, probabilities, error = bootstrap_rho_s(pairs[genes[0]], pairs[genes[1]],
                                              n_draws=10_000, seed=20261129)
print(draws.mean(), draws.var(ddof=1), error)
```

```bash
PYTHONPATH=package python -m unittest discover -s paper_analysis/extended_figures/null_distribution_plots/analysis_code -v
```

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
null_lines_plot_data.csv      scenario, statistic, replicate, observed, z_analytical, z_shuffle, null_method, sigma, null_mean, null_sd, threshold_z,
threshold_low, threshold_high,
n_shuffles, bin_width, sd_ratio (shuffle SD / sigma)
```

* **Usage**: python plot_null_distributions.py

## Run the full figure

Requires the Figure 2 and 3 merged simulation archives and reference tables under `final_figure_data/`.

```bash
source env.sh                                 # from the repository root
N=paper_analysis/extended_figures/null_distribution_plots
# 1. numerical nulls: check analysis_code/null_settings.json first
python $N/analysis_code/shuffle_nulls.py
# 2. plots
python $N/plot_code/plot_null_distributions.py
```
