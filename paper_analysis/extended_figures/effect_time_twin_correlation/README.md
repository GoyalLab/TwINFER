# extended_figures / effect_time_twin_correlation

## Code

| Script | Does |
|---|---|
| `analysis_code/twin_correlations_over_time.py` | Twin correlations rho, rho_s and rho_Delta at every measurement time after division (extended figure: effect_time_twin_correlation). |
| `plot_code/plot_twin_correlations_over_time.py` | Twin correlations rho, rho_s and rho_Delta against the measurement time after division, for X, Y; X -> Y; X, Y with two states (extended figure: effect_time_twin_correlation). |

## plot_twin_correlations_over_time.py

**Produces**

```
final_plots/extended_figures/effect_time_twin_correlation/twin_correlations_over_time_X_Y.pdf, twin_correlations_over_time_X_to_Y.pdf,
twin_correlations_over_time_X_Y_two_states.pdf  (one PDF per scenario, each 234 x 189 pt)
final_plots/extended_figures/effect_time_twin_correlation/legend_twin_correlations_over_time.pdf  (468 pt wide key)
```

**Input**

```
final_figure_data/extended_figures/effect_time_twin_correlation/analysis_data/twin_correlations_over_time.csv
(analysis_code/twin_correlations_over_time.py: 3000 twin pairs per replicate, the cells of the heterogeneity_vs_regulation analysis)
```

**Plot data**

```
final_figure_data/extended_figures/effect_time_twin_correlation/plot_data/twin_correlations_over_time_plot_data.csv
(scenario, statistic, time_step, median, q25, q75, n_replicates)
```

* **Usage**: $TWINFER_PYTHON plot_twin_correlations_over_time.py

## Run

```bash
source env.sh                                 # from the repository root
E=paper_analysis/extended_figures/effect_time_twin_correlation
# edit analysis_code/twin_correlations_over_time_settings.json first (replicates, n_twins, processes); about 10-15 min with 3 processes
$TWINFER_PYTHON $E/analysis_code/twin_correlations_over_time.py
$TWINFER_PYTHON $E/plot_code/plot_twin_correlations_over_time.py
```

At 20 h the analysis reproduces the stored heterogeneity_vs_regulation z-score table and stops otherwise.
