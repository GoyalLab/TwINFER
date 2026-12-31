# supplementary_analysis / additional_benchmark_methods

BEELINE methods that are not in the main benchmark figures, on the benchmark simulations of `paper_analysis/benchmarks/`. On the two time points every method gets the same cells as the main methods.

| Method | Code used | Time points | Shown in |
|---|---|---|---|
| GENIE3 (unjittered), the default | `paper_analysis/benchmarks/beeline/` | 1 h + 20 h | `additional_methods_*.pdf` |
| LEAP | CRAN archive, version 0.2 | 1 h + 20 h, 48 h | `additional_methods_*.pdf`, `additional_methods_48h_*.pdf` |
| SCRIBE | github.com/cole-trapnell-lab/Scribe, dd2fe60 | 1 h + 20 h, 48 h | `additional_methods_*.pdf`, `additional_methods_48h_*.pdf` |
| GRISLI | github.com/PCAubin/GRISLI, fc7ac01 | 1 h + 20 h, 48 h | `additional_methods_*.pdf`, `additional_methods_48h_*.pdf` |
| GRNVBEM | github.com/mscastillo/GRNVBEM, 3026950 | 1 h + 20 h | `grnvbem_vs_coexpression_*.pdf` |
| SINGE | github.com/gitter-lab/SINGE, 5c2c74f | 48 h | `additional_methods_48h_*.pdf` |
| SINCERITIES | github.com/CABSEL/SINCERITIES, a908026 | 48 h | `additional_methods_48h_*.pdf` |
| SCODE | `paper_analysis/benchmarks/beeline/` | 48 h (1 h + 20 h in the main figures) | `additional_methods_48h_*.pdf` |

The 48 h data have 500 cells at each of 48 hours, so 24,000 cells per simulation as in the main benchmark. They are for the methods that order cells in time. TwINFER uses two time points only, and its 1 h + 20 h score is the reference in the 48 h figures. SINGE and SINCERITIES need more than two time points. GRNVBEM gives no usable posterior in part of the fits (1 h + 20 h: 60 of 70 real and 497 of 670 synthetic fits gave a result), so it is compared with co-expression on the fits that gave a result. SCSGL with the densities of its authors' resampling approach is in `../scsgl_densities/`.

`radar_plots/` has a radar plot of every `additional_methods_*.pdf` figure (`*_radar.pdf`), from the same tables. Each axis is one real network, or one synthetic network type (mean over its networks); the numbers are explained in `$TWINFER_PROJECT_ROOT/final_plots/benchmarks/synthetic_network/radar/synthetic_radar_axes_key.pdf`, written by `paper_analysis/benchmarks/synthetic_network/plot_code/plot_radar_synthetic_networks.py`. The dashed line is a random ranking. The plotted values are in `plot_data/additional_methods_*_radar.csv`.

`line_plots/` has one line per network, with the median and the interquartile range (IQR, 25th to 75th percentile) over the networks. `all_methods_*_lines.pdf`: 1 h + 20 h, the methods of the main figures and the additional ones; GENIE3 is the run with jitter shown in the main figures, GENIE3 (unjittered) the default. `additional_methods_48h_*_lines.pdf`: the methods of the 48 h bar plots. Synthetic networks are coloured by network set. The dashed line is a random ranking (top-k F1: the median base rate; in the bar plots the mean). The plotted values are in `plot_data/*_lines.csv`, the medians and quartiles in `plot_data/*_lines_summary.csv`.

| Folder | Contents |
|---|---|
| `analysis_code/leap_scribe/` | LEAP and SCRIBE on the main benchmark data; `compare.py` scores them |
| `analysis_code/leap_scribe_48h/` | LEAP and SCRIBE on 48 time points, to test whether more time points help; `compare_48h.py` scores them |
| `analysis_code/matlab_methods/` | GRISLI, GRNVBEM and SINGE in MATLAB R2018a; `score_methods.py` scores them and SINCERITIES |
| `analysis_code/sincerities_48h/` | SINCERITIES |
| `analysis_code/coexpression_48h.py` | co-expression on the 48 h cells |
| `analysis_code/make_plot_data.py` | the tables of the figures |
| `plot_code/plot_additional_methods.py` | the figures |

Each folder has a `settings.json` with every path and parameter, and `.sbatch` files for SLURM. The authors' code is not in this repository: download it at the commits above and set the paths in `settings.json`.

```bash
source env.sh                                   # from the repository root
python3 paper_analysis/supplementary_analysis/additional_benchmark_methods/analysis_code/make_plot_data.py
python3 paper_analysis/supplementary_analysis/additional_benchmark_methods/plot_code/plot_additional_methods.py
```

Data: `$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/additional_benchmark_methods/`. Plots: `$TWINFER_PROJECT_ROOT/final_plots/supplementary_analysis/additional_benchmark_methods/`.
