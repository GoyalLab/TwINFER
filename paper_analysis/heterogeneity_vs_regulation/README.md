# heterogeneity_vs_regulation

Two genes, A and B, simulated without regulation (A,B) and with regulation (A → B: A activates B), in a single state and in two states
(two states: 3,000 twin pairs from a low-k_on simulation pooled with 3,000 from a high-k_on simulation of the same replicate). Each simulated system has 12,000 clones, the budget of the two-time-point design: 3,000 twin clones at t1, 3,000 at t2 and 6,000 cross clones (1 : 1 : 2).
For each scenario, 100 replicates are scored with `z_rho`, `z_rho_s` and `z_rho_Delta` (`twinfer.inference.covariance_decomposition_z_scores`) using only 3,000 twin pairs at t2 (20 h after division): a random subset of the first 6,000 clones of the system (for two states, of the pooled 3,000 low + 3,000 high).

Outputs (in `final_plots/heterogeneity_vs_regulation/`): `z_rho_3000_twins.pdf`, `z_rho_s_3000_twins.pdf`, `z_rho_delta_3000_twins.pdf`
(3,000 twin pairs at t2; the plot script's default `--n-twins 3000`).
Part of this analysis lives with the extended figures (see "Extended figures built on this simulation" at the end).

## Requirements

- Python environment with `twinfer` installed.
- Environment file: `cp env.sh.example env.sh` in the repository root (`code/TwINFER`) and set the two lines of its section A: `TWINFER_PROJECT_ROOT` (your project folder) and `TWINFER_PYTHON` (full path of the python with `twinfer`). Then run every command below from the repository root after `source env.sh`; it also sets `PYTHONPATH`. (Exporting the two variables before `source env.sh` works as well.)
- Step 1 needs a SLURM cluster: 60 array tasks, 20 cores, 12 GB and a 4 h limit each (about 2.5 h expected), about 1,250 CPU-hours and 34 GB of disk in total. The finished archives are about 7 GB. Steps 2 and 3 need no SLURM: step 2 runs 8 worker processes by default (`--jobs 8`; lower it on a shared or login node, e.g. `--jobs 4`) and reads the six archives (about 1.2 GB each, compressed); step 3 is a single short process.

## Quick start: re-make the plots from the stored simulations

```bash
source env.sh
$TWINFER_PYTHON paper_analysis/heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py
$TWINFER_PYTHON paper_analysis/heterogeneity_vs_regulation/plot_code/plot_z_scores_twins.py
```

This reads `final_figure_data/heterogeneity_vs_regulation/simulation_data/merged_12k/` (the stored simulations) and overwrites the stored z-score table.

## From scratch

```bash
source env.sh                                # after editing section A of env.sh, see Requirements

# 1. simulations: edit simulation_code/simulation_settings.json first
#    (input_dir, output_dir -- the last folder must be named merged_12k --, n_cells, n_systems, workers/cores)
#    and the account/partition in the #SBATCH header of the launcher
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_systems.sbatch

# 2. z-scores; --simulation-dir is the folder that CONTAINS merged_12k/ (the parent of output_dir)
$TWINFER_PYTHON paper_analysis/heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py --simulation-dir $TWINFER_PROJECT_ROOT/final_figure_data/heterogeneity_vs_regulation/simulation_data_regenerated

# 3. plots
$TWINFER_PYTHON paper_analysis/heterogeneity_vs_regulation/plot_code/plot_z_scores_twins.py
```

| Step | Script | Output |
|---|---|---|
| 1 | `simulation_code/simulate_systems.py` (launched by `run_simulate_systems.sbatch`; model in `simulation_configs.py`) | `<configuration>.tar.gz` for A_B, A_B_low_k_on, A_B_high_k_on, A_to_B, A_to_B_low_k_on, A_to_B_high_k_on: 100 systems of 12,000 clones each |
| 2 | `analysis_code/twin_covariance_decomposition_z_scores.py` | `final_figure_data/heterogeneity_vs_regulation/analysis_data/twin_covariance_decomposition_z_scores.csv` (one row per scenario × replicate × number of twin pairs; the plot uses N = 3000) |
| 3 | `plot_code/plot_z_scores_twins.py` | the three PDFs above, and the plotted values in `final_figure_data/heterogeneity_vs_regulation/plot_data/3000_twins/` |

Folders: data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/heterogeneity_vs_regulation/`
(`simulation_data/`, `analysis_data/`, `plot_data/`); plots go to `$TWINFER_PROJECT_ROOT/final_plots/heterogeneity_vs_regulation/`.
The analysis and plot scripts take other paths as arguments (see their headers); the simulation reads its paths from `simulation_settings.json`.

Notes:
- If you change `n_systems` or `systems_per_task`, change `--array` in the launcher to match (6 configurations × ceil(n_systems / systems_per_task) tasks, minus 1). A resubmitted task skips the systems and archives that are already finished.
- Step 2 uses systems 0-99 by default (`--reps` to change).
- The plot script plots N = 3000 twin pairs (`--n-twins`, default 3000).

Check: step 2 writes the csv, step 3 writes the three PDFs.

`simulation_code/README.md` lists the simulation settings in detail.

## Extended figures built on this simulation

Each has its own README with the run commands (all under `paper_analysis/extended_figures/`).

| Folder | What | Relation to this folder |
|---|---|---|
| `size_effect/` | effect of the number of twin pairs on the z-scores (`plot_code/plot_n_twins_effect.py`) | reads the csv made in step 2 here, so run step 2 first (the folder's other scripts belong to causal_direction_inference) |
| `null_distribution_plots/` | shuffle (scrambled) nulls of z_rho, z_rho_s and z_rho_Delta next to the analytical null SD | re-shuffles the cells of the four scenarios read from the stored `simulation_data/merged_12k/` with this folder's loader; the first N twin pairs are the cells of the N row of the step 2 csv |
| `effect_time_twin_correlation/` | twin correlations at every time 0-48 h after division | same stored systems and the same cells as step 2; at 20 h it must reproduce the step 2 csv, otherwise it stops |
| `dropout/` | z-scores after inducing dropout | scores the stored systems with this folder's scoring code; at no dropout (q = 0) it must reproduce the step 2 csv, otherwise it stops |
| `capture_thinning/` | z-scores after capture thinning / cell-level capture variation | scores the stored systems with this folder's scoring code |
