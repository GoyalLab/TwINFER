# extended_figures / drift_simulation

**`replicate` has two meanings.** In the archives, their manifests and all result tables, the replicate is the number of the simulation (0-99).
Inside a simulation file, the column `replicate` is the twin: 1 or 2, the two sister cells of the clone `clone_id`.

## Code

| Script | Does |
|---|---|
| `simulation_code/run_simulate_drift_replicates.sbatch` | SLURM / shell launcher |
| `simulation_code/simulate_drift_replicates.py` | Extended figure drift_simulation, drift scenarios: simulate 100 replicates of 12,000 clones for X_Y and X_to_Y and store them as <output_dir>/drift_<network>.tar.gz, the layout the analyses |
| `analysis_code/drift_simulation_analysis.py` | Drift simulation (k_on ramp) for the extended figure: state trajectories and the z-scores of the twin statistics, the twin cross-correlation and the hESC direction score L. |
| `analysis_code/run_drift_simulation_analysis.sbatch` | SLURM / shell launcher |
| `plot_code/plot_drift_simulation.py` | Drift simulation (k_on ramp) extended figure: state trajectories (mean +- SD) and the z-scores of the drift replicates. |

## plot_drift_simulation.py

**Produces**

```
final_plots/extended_figures/drift_simulation/
trajectory_mRNA_y_<network>.pdf, trajectory_mRNA_x_<network>.pdf  mean +- SD of Y (X) mRNA per state over 0-48 h, replicate 0
(state alpha = the low k_on branch, state beta = the high branch; dashed line t1 = 1 h, dash-dot t2 = 20 h)
z_scores_drift.pdf  box plots over the 100 replicates per network: z_rho and z_rho_Delta (twin pairs at t2 = 20 h),
z_rho_dag X(t1) -> Y(t2) and Y(t1) -> X(t2), and the persistence-adjusted twin cross-correlation z_L (both directions; shuffle z of 10,000
re-pairings); dashed lines at +-1.96 (p = 0.05 two-sided)
```

**Input**

```
final_figure_data/extended_figures/drift_simulation/analysis_data/{trajectory,z_scores}_<network>.csv
(analysis_code/drift_simulation_analysis.py). No analysis here.
```

* **Plot data**: final_figure_data/extended_figures/drift_simulation/plot_data/{trajectory_plot_data.csv, z_scores_plot_data.csv}
* **Usage**: $TWINFER_PYTHON plot_drift_simulation.py

## Run

Scenarios where k_on of both genes drifts into one of two states after division (X,Y and X → Y). Simulated and scored in this folder; the plot reads only the analysis tables.

```bash
source env.sh                                 # from the repository root
# 1. simulate: edit simulation_code/drift_settings.json first (input_dir = the heterogeneity_vs_regulation input_folder; output_dir);
#    20 array tasks (2 networks x 10 blocks of 10 replicates), 20 cores, 8 GB, 4 h each; about 400 CPU-hours and 12 GB of disk. Set --account/--partition first.
sbatch paper_analysis/extended_figures/drift_simulation/simulation_code/run_simulate_drift_replicates.sbatch
# 2. analysis: edit analysis_code/drift_settings.json first (simulation_dir = the folder that holds drift_X_Y.tar.gz and drift_X_to_Y.tar.gz);
#    array 0-1, one task per network (or: $TWINFER_PYTHON drift_simulation_analysis.py <0 | 1>)
sbatch paper_analysis/extended_figures/drift_simulation/analysis_code/run_drift_simulation_analysis.sbatch
# 3. plots
$TWINFER_PYTHON paper_analysis/extended_figures/drift_simulation/plot_code/plot_drift_simulation.py
```


## Fixed-k comparison

Both the drift and two-state runs use the same score function. The analytic SD
of L under re-pairing is `sqrt(var(e) * var(target) / (m - 1))`, with divisor m
in both variances. The target ranks are standardized, but the residual e can
have a different variance. The analysis saves this SD as `L_<d>_formula_sd`
and divides the signed L by it in `z_L_<d>_formula`. Re-run the analysis to
regenerate these columns. The plots continue to use `z_L_<d>_shuffle`.
This calculation conditions on k and excludes uncertainty in its estimation.
