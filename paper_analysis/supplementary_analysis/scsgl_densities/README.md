# supplementary_analysis / scsgl_densities

SCSGL needs the densities of positive and negative edges as input. The main benchmark uses 0.45 for both. Here they are estimated for every simulation with the resampling approach of the scSGL paper (100 shuffles, 5th and 95th percentiles), and the scores are compared.

The approach fails when it estimates a density of zero. The scatter plots show these networks as open circles if it failed in every simulation. For the other networks, both settings are averaged over the simulations in which it ran.

| File | Does |
|---|---|
| `analysis_code/settings.json` | paths and parameters |
| `analysis_code/run_procedure.py` | estimates the densities and runs SCSGL (python of the SCSGL environment) |
| `analysis_code/score.py` | scores both settings with the functions of the benchmark |
| `analysis_code/run.sbatch` | runs these two steps |
| `analysis_code/make_scatter_plot_data.py` | the table of the figures |
| `plot_code/plot_scsgl_density_scatter.py` | the figures |

```bash
source env.sh                                   # from the repository root
cd paper_analysis/supplementary_analysis/scsgl_densities
sbatch analysis_code/run.sbatch
python3 analysis_code/make_scatter_plot_data.py
python3 plot_code/plot_scsgl_density_scatter.py
```
