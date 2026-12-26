# causal_direction_inference

Figure 2: "Twin cross-correlations allow inference of causal relations".

Two genes A and B in six scenarios: no link (A, B), A → B, A ⊣ B, A ⊣ B and B ⊣ A, A ⊣ B and B → A, A → B and B → A.
Each system has 12,000 clones. The clones are split at random 1 : 1 : 2 into:
- 3,000 twin pairs measured at t1 = 1 h after division;
- 3,000 twin pairs measured at t2 = 20 h;
- 6,000 cross pairs, one sister measured at t1 and the other at t2.

The cross pairs give the cross-time correlations ρ̂†(A(t1), B(t2)) and ρ̂†(B(t1), A(t2)); a link A → B appears in the first, B → A in the second.
The twin pairs give the covariance decomposition z-scores of each time point (z_ρ̂, z_ρ̂s, z_ρ̂Δ). There are 100 systems per scenario.

## Folders

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulation_settings.json`, `simulation_configs.py`, `simulate_systems.py`, `run_simulate_systems.sbatch`, `README.md` | the four scenarios with a reverse or repressive link (A ⊣ B; A ⊣ B, B ⊣ A; A ⊣ B, B → A; A → B, B → A): 100 systems of 12,000 clones each, stored as `<scenario>.tar.gz`. A, B and A → B are the single-state simulations of `heterogeneity_vs_regulation`, linked into the same folder |
| `analysis_code/` | `score_causal_scenarios.py` | z-scores of every scenario and system → `analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv` |
| | `cross_time_correlation_matrices.py` | the 2 x 2 cross-time correlation matrix of every system → `analysis_data/merged_12k_100systems/cross_time_correlation_matrices_12k.csv` |
| | `twin_cross_correlation_z_scores.py` | the scenarios and the reader of the 12,000-clone systems, used by the two scripts above |
| `plot_code/` | `plot_z_scores_cross_correlation.py` | `z_rho_t2`, `z_rho_s_t2`, `z_rho_delta_t2`, `z_dagger` |
| | `plot_cross_correlation_scores.py` | `rho_cross` |
| | `plot_cross_time_correlation_matrices.py` | `matrix_<scenario>` and `matrix_colour_bar` |

Every plot script also writes the plotted values to `plot_data/12k_clones/`.

## Data

Under `$TWINFER_PROJECT_ROOT/final_figure_data/causal_direction_inference/`:

| Folder | Content |
|---|---|
| `simulation_data/merged_12k/<scenario>.tar.gz` | the 12,000-clone systems read by the analysis, all six scenarios. In the stored data of the figure, system p = 6,000-clone replicate 2p (clones 0-5999) followed by replicate 2p + 1 (clones 6000-11999); `simulation_code/` simulates 12,000-clone systems directly in the same layout |
| `analysis_data/merged_12k_100systems/` | the analysis tables |
| `plot_data/12k_clones/` | the plotted values |

Plots go to `$TWINFER_PROJECT_ROOT/final_plots/causal_direction_inference/12k_clones/`.

## Requirements

- Python environment with `twinfer` installed.
- `cp env.sh.example env.sh` in the repository root and set the two lines of its section A (`TWINFER_PROJECT_ROOT`, `TWINFER_PYTHON`).
- Run every command from the repository root after `source env.sh`.
- Only the simulations need a SLURM cluster.

## Quick start: re-make the tables and plots from the stored simulations

```bash
source env.sh
PA=paper_analysis/causal_direction_inference

# 1. tables (100 systems per scenario); this overwrites the stored tables
$TWINFER_PYTHON $PA/analysis_code/score_causal_scenarios.py --jobs 8
$TWINFER_PYTHON $PA/analysis_code/cross_time_correlation_matrices.py --jobs 8

# 2. plots
$TWINFER_PYTHON $PA/plot_code/plot_z_scores_cross_correlation.py
$TWINFER_PYTHON $PA/plot_code/plot_cross_correlation_scores.py
$TWINFER_PYTHON $PA/plot_code/plot_cross_time_correlation_matrices.py
```

To re-make only the plots, skip step 1. Every plot script takes `--data`, `--out-dir` and `--plot-data-dir` for other tables or folders.

## From scratch

```bash
source env.sh

# 1. simulations (settings: simulation_code/simulation_settings.json of each folder; account and partition: the #SBATCH lines)
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_systems.sbatch     # A_B and A_to_B, linked into this figure's folder
sbatch paper_analysis/causal_direction_inference/simulation_code/run_simulate_systems.sbatch      # the other four scenarios

# 2. tables; --simulation-dir is the folder that CONTAINS merged_12k/ (the parent of output_dir in the settings)
S=$TWINFER_PROJECT_ROOT/final_figure_data/causal_direction_inference/simulation_data_regenerated
$TWINFER_PYTHON paper_analysis/causal_direction_inference/analysis_code/score_causal_scenarios.py --jobs 8 --simulation-dir $S
$TWINFER_PYTHON paper_analysis/causal_direction_inference/analysis_code/cross_time_correlation_matrices.py --jobs 8 --simulation-dir $S

# 3. plots: as in the quick start
```

## Settings

| Setting | Value |
|---|---|
| Clones per system | 12,000 |
| Systems per scenario | 100 |
| Time points | t1 = 1 h, t2 = 20 h after division |
| Clone split | 1 : 1 : 2 (3,000 twin pairs at t1, 3,000 at t2, 6,000 cross pairs), seed 101010 + system |
| Variance of the z-scores | `exact` (package default); twin-clone cells only |
| Call threshold | \|z\| > 1.96 (two-sided p < 0.05), no multiple-testing correction |
