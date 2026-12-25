# extended_figures / binomial_division

## Code

| Script | Does |
|---|---|
| `analysis_code/cross_correlation_perfect_binomial.py` | Cross-time correlation of the four heterogeneity_vs_regulation scenarios with perfect (identical) and binomial division (extended figure: binomial_division). |
| `plot_code/plot_binomial_division.py` | Perfect vs binomial division: z-scores of the four heterogeneity_vs_regulation scenarios (extended figure: binomial_division). |

## plot_binomial_division.py

**Produces**

```
final_plots/extended_figures/binomial_division/
z_rho_perfect_binomial.pdf, z_rho_s_perfect_binomial.pdf, z_rho_delta_perfect_binomial.pdf
per scenario two boxes: perfect division (solid) and binomial division (dashed); 100 systems, N = 3000 twin pairs at 20 h
z_rho_cross_perfect_binomial.pdf
per scenario four boxes: perfect x(t1)->y(t2) (solid), perfect y(t1)->x(t2) (long dash), binomial x(t1)->y(t2) (short dash),
binomial y(t1)->x(t2) (dash-dot); 6000 cross clones, t1 = 1 h, t2 = 20 h
x axis: the four heterogeneity_vs_regulation networks (X,Y | X->Y | X->Y 2 states | X,Y 2 states), network names and the causal_direction_inference colour
rule (blue median z > 1.96, red < -1.96, grey otherwise); dashed lines at +-1.96.
```

**Inputs**

```
perfect twin z-scores  final_figure_data/heterogeneity_vs_regulation/analysis_data/twin_covariance_decomposition_z_scores.csv (shipped)
binomial twin z-scores final_figure_data/extended_figures/binomial_division/analysis_data/twin_covariance_decomposition_z_scores_binomial.csv
(the final heterogeneity_vs_regulation analysis with --simulation-dir .../simulation_data_binomial)
cross-correlations     final_figure_data/extended_figures/binomial_division/analysis_data/cross_correlation_perfect_binomial.csv
(analysis_code/cross_correlation_perfect_binomial.py)
```

**Plot data**

```
final_figure_data/extended_figures/binomial_division/plot_data/binomial_division_plot_data.csv (statistic, division, direction,
scenario, system, value): every plotted value.
```

* **Usage**: python plot_binomial_division.py

## Producing the binomial simulation (needed by the analysis above)

There is no separate binomial simulator. The binomial systems are made by the **heterogeneity_vs_regulation simulation code**
(`paper_analysis/heterogeneity_vs_regulation/simulation_code/simulate_12k_systems.py`, same six configurations and model) run with a different
settings file, `binomial_settings.json` (`"divide_binomial": true, "p_major": 0.5`): at division every mRNA and protein count of the mother is
doubled and split binomially between the sisters, instead of both sisters getting the mother's counts.

| File (`simulation_code/` of this folder) | Role |
|---|---|
| `binomial_settings.json` | the settings to edit: `input_dir`, `output_dir` (last folder must be named `merged_12k`), `n_cells`, `n_systems`, `systems_per_task`, `workers`, `cores_per_worker` |
| `run_simulate_binomial_12k_systems.sbatch` | SLURM array of 30 tasks (6 configurations x 5 blocks of 20 systems), 40 cores, 20 GB, 4 h each; about 1,160 CPU-hours and 34 GB; set `--account`/`--partition` first. It changes into the heterogeneity_vs_regulation simulation folder and runs `simulate_12k_systems.py` with the full path of `binomial_settings.json` |

```bash
source env.sh                                # from the repository root
# 1. simulate (edit binomial_settings.json first)
sbatch paper_analysis/extended_figures/binomial_division/simulation_code/run_simulate_binomial_12k_systems.sbatch
# 2. twin z-scores of the binomial systems: the heterogeneity_vs_regulation scoring script, pointed at the binomial folder
python paper_analysis/heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py \
    --simulation-dir <folder that contains the binomial merged_12k> \
    --out final_figure_data/extended_figures/binomial_division/analysis_data/twin_covariance_decomposition_z_scores_binomial.csv
# 3. cross-time correlations and the plot: analysis_code/cross_correlation_perfect_binomial.py, plot_code/plot_binomial_division.py
```

To simulate by hand instead of with SLURM, run the heterogeneity_vs_regulation script from its folder with the settings path and a task number:
`python simulate_12k_systems.py <full path of binomial_settings.json> <task>`.
