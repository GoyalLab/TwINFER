# extended_figures / dropout

## Code

| Script | Does |
|---|---|
| `analysis_code/run_score_dropout.sbatch` | SLURM / shell launcher |
| `analysis_code/score_dropout.py` | Dropout (Chan et al. / BEELINE procedure) on the heterogeneity_vs_regulation and causal_direction_inference simulations: scores them after inducing dropouts. |
| `plot_code/plot_dropout.py` | Plots how the z-scores shift with the dropout level. |

## plot_dropout.py

**Produces**

```
final_plots/extended_figures/dropout/
z_rho_dropout.pdf, z_rho_s_dropout.pdf, z_rho_Delta_dropout.pdf
the four heterogeneity_vs_regulation scenarios (1-4: X,Y | X->Y | X->Y 2 states | X,Y 2 states), N = 3000 twin pairs at 20 h, 100 replicates
z_rho_dag_xy_dropout.pdf, z_rho_dag_yx_dropout.pdf
the six causal_direction_inference scenarios (1-6: X,Y | X->Y | X-|Y | X-|Y & Y-|X | X-|Y & Y->X | X->Y & Y->X), twin cross-correlation
x(t1) -> y(t2) and y(t1) -> x(t2), 6000 cross clones, t1 = 1 h, t2 = 20 h, 100 replicates
per network three boxes: no dropout (q = 0, solid), q = 50 (dashed), q = 70 (dotted); network names on the x axis and
the causal_direction_inference colour rule (blue median z > 1.96, red < -1.96, grey otherwise; causal_direction_inference network order);
dashed grey lines at +-1.96.
```

* **Inputs**: final_figure_data/extended_figures/dropout/analysis_data/{heterogeneity_dropout.csv, causal_direction_dropout.csv}
* **Plot data**: final_figure_data/extended_figures/dropout/plot_data/dropout_plot_data.csv (statistic, q, scenario, replicate, value): every plotted value.
* **Usage**: $TWINFER_PYTHON plot_dropout.py

## Run

```bash
source env.sh                                 # from the repository root
D=paper_analysis/extended_figures/dropout
# 1. scores after dropout: edit analysis_code/dropout_settings.json first (q values, replicates, N, jobs); about 10-20 min reading the archives, then scoring
$TWINFER_PYTHON $D/analysis_code/score_dropout.py                    # or: sbatch $D/analysis_code/run_score_dropout.sbatch
# 2. plots (reads analysis_data/heterogeneity_dropout.csv and causal_direction_dropout.csv)
$TWINFER_PYTHON $D/plot_code/plot_dropout.py
```

At q = 0 the script reproduces the stored heterogeneity_vs_regulation and causal_direction_inference tables and stops otherwise.
