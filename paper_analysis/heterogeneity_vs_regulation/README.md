# heterogeneity_vs_regulation

Two genes, A and B, simulated with and without regulation (A,B: no link; A → B: A activates B) in six scenarios:

| scenario | cells |
|---|---|
| A,B / A → B, single state | one population |
| A,B / A → B, 2 states | 3,000 twin pairs from a low-k_on population + 3,000 from a high-k_on population |
| (A,B / A → B, drift) | moved to the extended figure `paper_analysis/extended_figures/drift_simulation/` (not in the Figure 2 plots) |

For each scenario, 100 replicates with 6,000 twin pairs are scored 20 hours after division with `z_rho`, `z_rho_s` and `z_rho_Delta` (`twinfer.inference.covariance_decomposition_z_scores`). With 6,000 twin pairs, `z_rho` is significant in every replicate of every scenario except A,B single state (4 %); `z_rho_s` only in the scenarios with a shared state (2 states: 100 %; single state: 0-3 %); and `z_rho_Delta` detects regulation whether or not the cells have several states (A → B: 86-96 % of replicates; A,B: 4-9 %). A second set of plots shows how the z-scores change with the number of twin pairs (250 to 6,000).

## Code

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulation_configs.py` | settings of the six base configurations (single state, low k_on, high k_on; for A,B and A → B) |
| | `simulate_12k_systems.py`, `run_simulate_12k_systems.sbatch`, `simulation_settings.json` | 100 systems of 12,000 clones per configuration, stored as `<configuration>.tar.gz`; paths, sizes and cores are set in the json file |
| | (`simulate_drift_12k_systems.py`, `run_simulate_drift_12k_systems.sbatch`, `drift_settings.json`) | the drift scenarios: moved to `paper_analysis/extended_figures/drift_simulation/simulation_code/` |
| | `README.md` | all simulation settings |
| `analysis_code/` | `twin_covariance_decomposition_z_scores.py` | z-scores of the four plotted scenarios per system × number of twin pairs → `analysis_data/twin_covariance_decomposition_z_scores.csv` |
| | (`twin_covariance_decomposition_z_scores_drift.py`) | archived; the drift scenarios are scored in `paper_analysis/extended_figures/drift_simulation/analysis_code/` |
| `plot_code/` | `plot_z_scores_6000_twins.py` | `z_rho_6000_twins.pdf`, `z_rho_s_6000_twins.pdf`, `z_rho_delta_6000_twins.pdf` |
| | (`plot_n_twins_effect.py`) | moved to `paper_analysis/extended_figures/size_effect/plot_code/` (reads this figure's table) |

## Run

Data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/heterogeneity_vs_regulation/` (`input_folder/`, `simulation_data/`, `analysis_data/`); plots go to `$TWINFER_PROJECT_ROOT/final_plots/heterogeneity_vs_regulation/`. Every script accepts other paths as arguments (see its header).

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
export TWINFER_PYTHON=$(which python)          # the environment with twinfer installed
source env.sh                                  # from the repository root; used by the SLURM launchers

# 1. simulations (SLURM arrays); first edit simulation_code/simulation_settings.json and extended_figures/drift_simulation/simulation_code/drift_settings.json
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_12k_systems.sbatch
sbatch paper_analysis/extended_figures/drift_simulation/simulation_code/run_simulate_drift_12k_systems.sbatch

# 2. z-scores (--simulation-dir = the folder that holds the simulations' merged_12k/ output folder)
python paper_analysis/heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py --simulation-dir <folder>

# 3. plots
python paper_analysis/heterogeneity_vs_regulation/plot_code/plot_z_scores_6000_twins.py
python paper_analysis/extended_figures/size_effect/plot_code/plot_n_twins_effect.py   # number-of-twin-pairs effect (extended figure)
```

The analysis reads the 12,000-clone systems in `<simulation-dir>/merged_12k/` (systems 0-99 by default, `--reps`): N up to 6,000 twin pairs comes from clones 0-5999 of a system, N = 12,000 from the whole system. Without `--simulation-dir` it reads the stored systems of the figure (`final_figure_data/heterogeneity_vs_regulation/simulation_data/merged_12k/`, each made of two 6,000-clone simulations); `--source replicates` reads those 6,000-clone files directly and gives the same table.
