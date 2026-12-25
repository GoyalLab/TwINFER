# extended_figures / drift_simulation

## Code

| Script | Does |
|---|---|
| `simulation_code/run_simulate_drift_12k_systems.sbatch` | SLURM / shell launcher |
| `simulation_code/simulate_drift_12k_systems.py` | Extended figure drift_simulation, drift scenarios: simulate 100 systems of 12,000 clones for A_B and A_to_B and store them as <output_dir>/drift_<network>.tar.gz, the layout the analyses |
| `analysis_code/drift_simulation_analysis.py` | Drift simulation (k_on ramp) for the extended figure: state trajectories and the z-scores of the twin statistics, the cross-time correlation and the hESC direction score L. |
| `analysis_code/run_drift_simulation_analysis.sbatch` | SLURM / shell launcher |
| `plot_code/plot_drift_simulation.py` | Drift simulation (k_on ramp) extended figure: state trajectories (mean +- SD) and the z-scores of the drift systems. |

## plot_drift_simulation.py

**Produces**

```
final_plots/extended_figures/drift_simulation/
trajectory_mRNA_y_<network>.pdf, trajectory_mRNA_x_<network>.pdf  mean +- SD of Y (X) mRNA per state over 0-48 h, system 0
(state alpha = the low k_on branch, state beta = the high branch; dashed line t1 = 1 h, dash-dot t2 = 20 h), as the
earlier drift figure (archived plot.ipynb, plot_state_dynamics)
z_scores_drift.pdf  box plots over the 100 systems per network: z_rho and z_rho_Delta (twin pairs at t2 = 20 h),
z_dag X(t1) -> Y(t2) and Y(t1) -> X(t2), and the hESC direction score z_L (both directions; shuffle z of 10,000
re-pairings); dashed lines at +-1.96 (p = 0.05 two-sided)
```

**Input**

```
final_figure_data/extended_figures/drift_simulation/analysis_data/{trajectory,z_scores}_<network>.csv
(analysis_code/drift_simulation_analysis.py). No analysis here.
```

* **Plot data**: final_figure_data/extended_figures/drift_simulation/plot_data/{trajectory_plot_data.csv, z_scores_plot_data.csv}
* **Usage**: python plot_drift_simulation.py

## Run

Scenarios where k_on of both genes drifts into one of two states after division (A,B and A → B). Simulated and scored in this folder; the plot reads only the analysis tables.

```bash
source env.sh                                 # from the repository root
# 1. simulate: edit simulation_code/drift_settings.json first (input_dir = the heterogeneity_vs_regulation input_folder; output_dir, last folder merged_12k);
#    20 array tasks (2 networks x 10 blocks of 10 systems), 20 cores, 8 GB, 4 h each; about 400 CPU-hours and 12 GB of disk. Set --account/--partition first.
sbatch paper_analysis/extended_figures/drift_simulation/simulation_code/run_simulate_drift_12k_systems.sbatch
# 2. analysis: edit analysis_code/drift_settings.json first (simulation_dir = the folder that holds drift_A_B.tar.gz and drift_A_to_B.tar.gz);
#    array 0-1, one task per network (or: python drift_simulation_analysis.py <0 | 1>)
sbatch paper_analysis/extended_figures/drift_simulation/analysis_code/run_drift_simulation_analysis.sbatch
# 3. plots
python paper_analysis/extended_figures/drift_simulation/plot_code/plot_drift_simulation.py
```


## Fixed-k comparison

Both the drift and two-state runs use the same score function. The analytic SD
of L under re-pairing is `sqrt(var(e) * var(target) / (m - 1))`, with divisor m
in both variances. The target ranks are standardized, but the residual e can
have a different variance. The analysis saves this SD as `L_<d>_formula_sd`
and divides the signed L by it in `z_L_<d>_formula`. Re-run the analysis to
regenerate these columns. The plots continue to use `z_L_<d>_shuffle`.
This calculation conditions on k and excludes uncertainty in its estimation.
