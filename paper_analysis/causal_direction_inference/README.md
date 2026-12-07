# causal_direction_inference

Figure 3: "Twin cross-correlations allow inference of causal relations".

Two genes A and B in six scenarios: no link (A, B), A → B, A ⊣ B, A ⊣ B and B ⊣ A, A ⊣ B and B → A, A → B and B → A.
Each system has 12,000 clones. The clones are split at random 1 : 1 : 2 into:
- 3,000 twin pairs measured at t1 = 1 h after division;
- 3,000 twin pairs measured at t2 = 20 h;
- 6,000 cross pairs, one sister measured at t1 and the other at t2.

The cross pairs give the cross-time correlations ρ†(A(t1), B(t2)) and ρ†(B(t1), A(t2)). The direction test compares |ρ†| with the twin-shared
correlation |ρ_s| at t2 (z_dir). The twin pairs give the covariance decomposition z-scores of each time point (z_ρ, z_ρs, z_ρΔ).
There are 100 systems per scenario.

## Folders

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulation_settings.json`, `simulation_configs.py`, `simulate_12k_systems.py`, `run_simulate_12k_systems.sbatch`, `README.md` | the four scenarios with a reverse or repressive link (A ⊣ B; A ⊣ B, B ⊣ A; A ⊣ B, B → A; A → B, B → A): 100 systems of 12,000 clones each, stored as `<scenario>.tar.gz`. A, B and A → B are the single-state simulations of `heterogeneity_vs_regulation`, linked into the same folder |
| `analysis_code/` | `merged_replicates_12k.py` | z-scores and directed scores of every scenario and system → `analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv`, `directed_score_z_scores_12k.csv` |
| | `cross_time_correlation_matrix_12k.py` | the 2 x 2 cross-time correlation matrix of every system → `analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv` |
| | `twin_cross_correlation_z_scores.py`, `directed_score_z_scores.py` | functions and settings used by the two scripts above (scenarios, file lookup, the reader of the 12,000-clone systems, the directed-score statistics) |
| `plot_code/` | `plot_z_scores_cross_correlation.py` | `z_rho_t2`, `z_rho_s_t2`, `z_rho_delta_t2`, `z_dagger` |
| | `plot_cross_correlation_scores.py` | `rho_cross`, `rho_cross_minus_rho_s` |
| | `plot_directed_score_z.py` | `z_rho_cross_minus_rho_s`, `z_signed_rho_cross_minus_rho_s` |
| | `plot_scenario_and_direction_bars.py` | `scenario_and_direction_bars` (scenario calls and direction calls per scenario, threshold 1.96) |
| | `plot_cross_time_correlation_matrices.py` | `matrix_<scenario>`, `matrix_directed_score_<scenario>`, `matrix_z_directed_score_<scenario>` and their colour bars |

Every plot script also writes the plotted values to `plot_data/12k_clones/`.

## Data

Under `$TWINFER_PROJECT_ROOT/final_figure_data/causal_direction_inference/`:

| Folder | Content |
|---|---|
| `input_folder/` | connectivity matrices and `median_parameter.csv` of the simulations |
| `simulation_data/merged_12k/<scenario>.tar.gz` | the 12,000-clone systems read by the analysis, all six scenarios. In the stored data of the figure, system p = 6,000-clone replicate 2p (clones 0-5999) followed by replicate 2p + 1 (clones 6000-11999); `simulation_code/` simulates 12,000-clone systems directly in the same layout |
| `simulation_data/figure_3_1k/`, `simulation_data/figure_2_simulations_1000/` | the 6,000-clone replicates the stored systems were made from |
| `analysis_data/merged_12k_100systems/` | the analysis tables |
| `plot_data/12k_clones/` | the plotted values |

Plots go to `$TWINFER_PROJECT_ROOT/final_plots/causal_direction_inference/12k_clones/`.

## Run

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
source env.sh                                   # from the repository root
PA=paper_analysis/causal_direction_inference
F=$TWINFER_PROJECT_ROOT/final_figure_data/causal_direction_inference
D=$F/analysis_data/merged_12k_100systems
O=$TWINFER_PROJECT_ROOT/final_plots/causal_direction_inference/12k_clones
P=$F/plot_data/12k_clones

# 1. simulations (see simulation_code/README.md; edit simulation_code/simulation_settings.json first). Run the Figure 2 simulations too:
#    their A_B and A_to_B archives are linked into the same folder.
sbatch $PA/simulation_code/run_simulate_12k_systems.sbatch

# 2. analysis (100 systems per scenario; the defaults are the figure's settings and read the stored systems;
#    for a new simulation add --simulation-dir <folder that holds its merged_12k/ output folder>)
python $PA/analysis_code/merged_replicates_12k.py --jobs 8
python $PA/analysis_code/cross_time_correlation_matrix_12k.py --jobs 8

# 3. plots (since 2026-12-06 the script defaults are these 12,000-clone tables and folders, so the --data / --out-dir / --plot-data-dir arguments below can be left out; give them to plot another table)
python $PA/plot_code/plot_z_scores_cross_correlation.py --data $D/twin_cross_correlation_z_scores_12k.csv --out-dir $O --plot-data-dir $P
python $PA/plot_code/plot_cross_correlation_scores.py --data $D/twin_cross_correlation_z_scores_12k.csv --out-dir $O --plot-data-dir $P
python $PA/plot_code/plot_directed_score_z.py --data $D/directed_score_z_scores_12k.csv --out-dir $O --plot-data-dir $P
python $PA/plot_code/plot_scenario_and_direction_bars.py --data $D/twin_cross_correlation_z_scores_12k.csv \
    --directed-data $D/directed_score_z_scores_12k.csv --out-dir $O --plot-data-dir $P
python $PA/plot_code/plot_cross_time_correlation_matrices.py --data $D/cross_time_correlation_matrices_12k.csv \
    --z-table $D/twin_cross_correlation_z_scores_12k.csv --directed-data $D/directed_score_z_scores_12k.csv --out-dir $O --plot-data-dir $P
```

The analysis scripts read the 12,000-clone systems by default. For the stored data, `--source replicates` stacks replicates 2p and 2p + 1
of the 6,000-clone files instead and gives the same tables.

## Settings

| Setting | Value |
|---|---|
| Clones per system | 12,000 |
| Systems per scenario | 100 |
| Time points | t1 = 1 h, t2 = 20 h after division |
| Clone split | 1 : 1 : 2 (3,000 twin pairs at t1, 3,000 at t2, 6,000 cross pairs), seed 101010 + system |
| Variance of the z-scores | `exact` (package default); twin-clone cells only |
| Call threshold | \|z\| > 1.96 (two-sided p < 0.05), no multiple-testing correction |
