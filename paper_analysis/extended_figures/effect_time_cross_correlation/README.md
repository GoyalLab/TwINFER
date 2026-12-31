# extended_figures / effect_time_cross_correlation

## Code

| Script | Does |
|---|---|
| `analysis_code/cross_correlation_time_pairs.py` | Twin cross-correlation for every pair of measurement times (t1 < t2) of the causal_direction_inference repression and activation replicates (extended figure: effect_time_cross_correlation). |
| `plot_code/plot_cross_correlation_time_pairs.py` | Triangle heatmaps of the twin cross-correlation for every pair of measurement times t1 < t2 (extended figure: effect_time_cross_correlation). |

## plot_cross_correlation_time_pairs.py

* **Produces**: final_plots/extended_figures/effect_time_cross_correlation/cross_correlation_time_pairs.pdf
**Input**

```
final_figure_data/extended_figures/effect_time_cross_correlation/analysis_data/cross_correlation_time_pairs.csv
(analysis_code/cross_correlation_time_pairs.py). No analysis is done here.
```

**Plot data**

```
final_figure_data/extended_figures/effect_time_cross_correlation/plot_data/cross_correlation_time_pairs_plot_data.csv
(panel, scenario, t1, t2, rho_dag_xy, z_rho_dag_xy, significant, colour): every drawn cell.
```

* **Usage**: $TWINFER_PYTHON plot_cross_correlation_time_pairs.py

## Run

```bash
source env.sh                                 # from the repository root
E=paper_analysis/extended_figures/effect_time_cross_correlation
# edit analysis_code/cross_correlation_time_pairs_settings.json first (scenarios, replicate); about 1-2 min
$TWINFER_PYTHON $E/analysis_code/cross_correlation_time_pairs.py
$TWINFER_PYTHON $E/plot_code/plot_cross_correlation_time_pairs.py
```
