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
| `rho_dag_xy`, `rho_dag_yx` | Permute the cells at t2 against the cells at t1 in the cross group. |

The default `twin_statistics.rho_s_null` is `"constrained_bootstrap"`. The four targets
are `(0, f*rho, h_x, h_y)` for the shared, within-cell and two sister correlations.
The sister correlations are the raw estimates, including negative values. The
constraints apply to the fitted distribution. Individual resamples fluctuate.

At zero shared correlation, the decomposition
`rho = rho_s + rho_Delta * sqrt((1-h_x)*(1-h_y))` gives
`abs(f*rho) <= sqrt((1-h_x)*(1-h_y))`. Even a target inside that bound can
fail to fit on the observed pairs. We find `f` numerically over those pairs.
The fit uses exponential weights with four fixed, standardized pair contributions.
Each least-squares evaluation recomputes weighted midranks with half the pair
probability per sister. We require an absolute error of at most `1e-8` per target.

We first test `f=1`. If this fails and `rho` is nonzero, we bisect `[0,1]` eight
times. A successful fit raises the lower endpoint and a failed fit lowers the
upper endpoint. If no midpoint passes, we test zero. We retain the largest
successful fraction among those tested. Failure at every trial or an undefined
draw raises an error. The optional `"pair_permutation"` diagnostic disrupts
within-cell correlation and runs only when explicitly requested.

The third result of `bootstrap_rho_s` and the numerical summary record
`rho_observed`, `rho_s_observed`, `rho_fraction`, `rho_0`, `h_x`, `h_y`,
`constraint_error`, `weight_ess` (the reciprocal of the sum of squared
probabilities), `max_pair_probability` and `z_rho_s_numerical`. The numerical
score uses the observed sign and the resampled mean and sample standard deviation.
The analytical package score still uses the observed within-cell correlation.
For `f < 1` its within-cell target differs from the one used in resampling.

## Quick check with the included mRNA sample

Run from the repository root after installing the package, or set `PYTHONPATH=package`.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from twinfer.inference.coexpression_decomposition_z_scores import sister_arrays
from twinfer.inference.numerical_z_scores import bootstrap_rho_s

table = pd.read_csv(next(Path("simulation_example_output_data").glob("*X_to_Y*.csv")))
genes = ["gene_1_mRNA", "gene_2_mRNA"]
_, pairs = sister_arrays(table, genes, time_step=20)
x, y = (pairs[gene] for gene in genes)                     # one row per twin pair, one column per sister
clone = np.repeat(np.arange(len(x)), 2)                    # one label per cell; clones can have any size from two cells
draws, probabilities, fit = bootstrap_rho_s(x.ravel(), y.ravel(), clone, n_draws=10_000, seed=20261129)
print(fit["rho_fraction"], fit["rho_0"], fit["z_rho_s_numerical"], fit["constraint_error"])
```

```bash
cd package && $TWINFER_PYTHON -m unittest -v tests.test_bootstrap_rho_s
```

## plot_null_distributions.py

**Produces**

```
final_plots/extended_figures/null_distribution_plots/null_distribution_<metric>.pdf, one per metric
(rho, rho_s, rho_Delta, rho_dag_xy = X(t1)->Y(t2), rho_dag_yx = Y(t1)->X(t2)), one 105.6 pt panel per scenario:
rho / rho_s / rho_Delta: the four heterogeneity_vs_regulation scenarios (X, Y | X -> Y | X -> Y, 2 states | X, Y, 2 states; 431.4 pt row);
rho_dag: the three causal_direction_inference scenarios (X, Y | X -> Y | X -| Y; 322.8 pt row). X = gene 1, Y = gene 2 (labels X / Y).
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
n_draws, bin_width, sd_ratio (shuffle SD / sigma)
```

* **Usage**: $TWINFER_PYTHON plot_null_distributions.py

## Run the full figure

Requires the heterogeneity_vs_regulation and causal_direction_inference simulation archives and reference tables under `final_figure_data/`.

```bash
source env.sh                                 # from the repository root
N=paper_analysis/extended_figures/null_distribution_plots
# 1. numerical nulls: check analysis_code/null_settings.json first
$TWINFER_PYTHON $N/analysis_code/shuffle_nulls.py
# 2. plots
$TWINFER_PYTHON $N/plot_code/plot_null_distributions.py
```
