# extended_figures / size_effect

## Code

| Script | Does |
|---|---|
| `analysis_code/cross_correlation_n_clones.py` | Effect of the number of clones on the twin cross-correlation of the causal_direction_inference scenarios (extended figure: size effect). |
| `plot_code/plot_n_clones_effect_cross_correlation.py` | Effect of the number of cross clones on the twin cross-correlation z-scores of the six causal_direction_inference scenarios (extended figure: size effect). |
| `plot_code/plot_n_twins_effect.py` | Effect of the number of twin pairs on z_rho, z_rho_s and z_rho_Delta for the six heterogeneity_vs_regulation scenarios. |

## plot_n_clones_effect_cross_correlation.py

**Produces**

```
final_plots/extended_figures/size_effect/z_rho_dag_xy_effect_n_clones.pdf   z of rho_dag X(t1) -> Y(t2)
final_plots/extended_figures/size_effect/z_rho_dag_yx_effect_n_clones.pdf   z of rho_dag Y(t1) -> X(t2)
(x = scenario, within each scenario one box per number of cross clones N, 100 replicates; shaded greyscale, light = few, dark = many).
```

**Input**

```
final_figure_data/extended_figures/size_effect/analysis_data/cross_correlation_n_clones.csv (made by
analysis_code/cross_correlation_n_clones.py); columns scenario, replicate, N, z_rho_dag_xy, z_rho_dag_yx. No analysis is done here.
```

**Plot data**

```
final_figure_data/extended_figures/size_effect/plot_data/z_rho_dag_n_clones_plot_data.csv (scenario, replicate, N, statistic, value) and
p_value_lines.csv (shared with plot_n_twins_effect.py: the same four lines).
```

* **Usage**: $TWINFER_PYTHON plot_n_clones_effect_cross_correlation.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]

## plot_n_twins_effect.py

**Produces**

```
z_rho_effect_n_twin.pdf, z_rho_s_effect_n_twin.pdf, z_rho_Delta_effect_n_twin.pdf
(x = scenario, within each scenario one box per number of twin pairs, 100 replicates; shaded greyscale, light = few, dark = many).
```

**Input**

```
final_figure_data/heterogeneity_vs_regulation/analysis_data/twin_coexpression_decomposition_z_scores.csv
(made by heterogeneity_vs_regulation/analysis_code/twin_coexpression_decomposition_z_scores.py);
columns scenario, replicate, N, z_rho, z_rho_s, z_rho_Delta. Other values of N in the csv are ignored. No analysis is done here.
```

* **Usage**: $TWINFER_PYTHON plot_n_twins_effect.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]

## Run

```bash
source env.sh                                 # from the repository root
S=paper_analysis/extended_figures/size_effect
# number of cross clones (causal_direction_inference): edit analysis_code/cross_correlation_n_clones_settings.json first (about 5-10 min with 3 processes)
$TWINFER_PYTHON $S/analysis_code/cross_correlation_n_clones.py
$TWINFER_PYTHON $S/plot_code/plot_n_clones_effect_cross_correlation.py
# number of twin pairs (heterogeneity_vs_regulation): reads the heterogeneity_vs_regulation z-score table (step 2 of paper_analysis/heterogeneity_vs_regulation), so run that first
$TWINFER_PYTHON $S/plot_code/plot_n_twins_effect.py
```
