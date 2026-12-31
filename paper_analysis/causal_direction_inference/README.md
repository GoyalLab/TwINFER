# causal_direction_inference

Figure 2: "Twin cross-correlations allow inference of causal relations".

Two genes X and Y in six scenarios: no link (X, Y), X → Y, X ⊣ Y, X ⊣ Y and Y ⊣ X, X ⊣ Y and Y → X, X → Y and Y → X.
Each replicate has 12,000 clones. The clones are split at random 1 : 1 : 2 into:
- 3,000 twin pairs measured at t1 = 1 h after division;
- 3,000 twin pairs measured at t2 = 20 h;
- 6,000 cross pairs, one sister measured at t1 and the other at t2.

The cross pairs give the twin cross-correlations ρ̂†(X(t1), Y(t2)) and ρ̂†(Y(t1), X(t2)); a link X → Y appears in the first, Y → X in the second.
The twin pairs give the co-expression decomposition z-scores of each time point (z_ρ̂, z_ρ̂s, z_ρ̂Δ). There are 100 replicates per scenario.

## Folders

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulation_settings.json`, `simulation_configs.py`, `simulate_replicates.py`, `run_simulate_replicates.sbatch`, `README.md` | the four scenarios with a reverse or repressive link (X ⊣ Y; X ⊣ Y, Y ⊣ X; X ⊣ Y, Y → X; X → Y, Y → X): 100 replicates of 12,000 clones each, stored as `<scenario>.tar.gz`. X, Y and X → Y are the single-state simulations of `heterogeneity_vs_regulation`, linked into the same folder |
| `analysis_code/` | `score_causal_scenarios.py` | z-scores of every scenario and replicate → `analysis_data/twin_cross_correlation_z_scores.csv` |
| | `twin_cross_correlation_matrices.py` | the 2 x 2 twin cross-correlation matrix of every replicate → `analysis_data/twin_cross_correlation_matrices.csv` |
| | `twin_cross_correlation_z_scores.py` | the scenarios and the reader of the 12,000-clone replicates, used by the two scripts above |
| `plot_code/` | `plot_z_scores_cross_correlation.py` | `z_rho_t2`, `z_rho_s_t2`, `z_rho_Delta_t2`, `z_rho_dag` |
| | `plot_cross_correlation_scores.py` | `rho_dag` |
| | `plot_twin_cross_correlation_matrices.py` | `matrix_<scenario>` and `matrix_colour_bar` |

Every plot script also writes the plotted values to `plot_data/`.

## Data

Under `$TWINFER_PROJECT_ROOT/final_figure_data/causal_direction_inference/`:

| Folder | Content |
|---|---|
| `simulation_data/<scenario>.tar.gz` | 100 replicates of 12,000 clones per scenario |
| `analysis_data/` | the analysis tables |
| `plot_data/` | the plotted values |

Plots go to `$TWINFER_PROJECT_ROOT/final_plots/causal_direction_inference/`.

## Requirements

- Python environment with `twinfer` installed.
- `cp env.sh.example env.sh` in the repository root and set the two lines of its section A (`TWINFER_PROJECT_ROOT`, `TWINFER_PYTHON`).
- Run every command from the repository root after `source env.sh`.
- Only the simulations need a SLURM cluster.

## Quick start: re-make the tables and plots from the stored simulations

```bash
source env.sh
PA=paper_analysis/causal_direction_inference

# 1. tables (100 replicates per scenario); this overwrites the stored tables
$TWINFER_PYTHON $PA/analysis_code/score_causal_scenarios.py --jobs 8
$TWINFER_PYTHON $PA/analysis_code/twin_cross_correlation_matrices.py --jobs 8

# 2. plots
$TWINFER_PYTHON $PA/plot_code/plot_z_scores_cross_correlation.py
$TWINFER_PYTHON $PA/plot_code/plot_cross_correlation_scores.py
$TWINFER_PYTHON $PA/plot_code/plot_twin_cross_correlation_matrices.py
```

To re-make only the plots, skip step 1. Every plot script takes `--data`, `--out-dir` and `--plot-data-dir` for other tables or folders.

## From scratch

```bash
source env.sh

# 1. simulations (settings: simulation_code/simulation_settings.json of each folder; account and partition: the #SBATCH lines)
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_replicates.sbatch     # X_Y and X_to_Y, linked into this figure's folder
sbatch paper_analysis/causal_direction_inference/simulation_code/run_simulate_replicates.sbatch      # the other four scenarios

# 2. tables; --simulation-dir is the output_dir of the settings
S=$TWINFER_PROJECT_ROOT/final_figure_data/causal_direction_inference/simulation_data_regenerated
$TWINFER_PYTHON paper_analysis/causal_direction_inference/analysis_code/score_causal_scenarios.py --jobs 8 --simulation-dir $S
$TWINFER_PYTHON paper_analysis/causal_direction_inference/analysis_code/twin_cross_correlation_matrices.py --jobs 8 --simulation-dir $S

# 3. plots: as in the quick start
```

## Settings

| Setting | Value |
|---|---|
| Clones per replicate | 12,000 |
| Replicates per scenario | 100 |
| Time points | t1 = 1 h, t2 = 20 h after division |
| Clone split | 1 : 1 : 2 (3,000 twin pairs at t1, 3,000 at t2, 6,000 cross pairs), seed 101010 + replicate |
| Variance of the z-scores | `exact` (package default); twin-clone cells only |
| Call threshold | \|z\| > 1.96 (two-sided p < 0.05), no multiple-testing correction |
