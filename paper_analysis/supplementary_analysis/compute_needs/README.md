# supplementary_analysis / compute_needs

Run time and memory of the eight methods of the main benchmark figures (TwINFER, SCODE, GENIE3 (jitter), GRNBoost2, SCSGL, PIDC, PPCOR and co-expression), each on one CPU core.

| Data set | Genes | Cells |
|---|---|---|
| `cycle_g3` | 3 | 24,000 |
| `grn_n6_e9_pos50_sign_ratio_network0` | 6 | 3,000, 6,000, 12,000 and 24,000 |
| `grn_n10_e10_c5_a0_pos50_network0` | 10 | 24,000 |
| `Pluripotent` (the largest real network) | 36 | 24,000 |

Three simulations of each. The cells and the parameters are those of the benchmark with two time points (1 h and 20 h). Smaller data sets use the first clones of the full one and keep its design: a quarter of the cells are twin pairs at 1 h, a quarter are twin pairs at 20 h, and half belong to clones with one cell at each time.

`/usr/bin/time -v` measures the program of each method from start to end, including starting it, reading the data and writing the result. Compare the methods by CPU time: wall time also depends on how fast the shared disk loads the software. SCODE includes its 6 runs, one after the other. TwINFER runs with the package defaults and gives all z-scores, the scenarios and the direction.

| File | Does |
|---|---|
| `analysis_code/settings.json` | data sets, methods, replicates and paths |
| `analysis_code/measure_compute_needs.py` | writes the inputs, runs one task, collects the times |
| `analysis_code/fit_twinfer_or_coexpression.py` | the measured program of TwINFER and co-expression |
| `analysis_code/run_measure_compute_needs.sbatch` | one task per method, data set and simulation (168 tasks) |
| `plot_code/plot_compute_needs.py` | the figure: CPU time against genes and against cells |

```bash
source env.sh                                   # from the repository root
cd paper_analysis/supplementary_analysis/compute_needs/analysis_code
$TWINFER_PYTHON measure_compute_needs.py prepare
sbatch --array=0-2,21-23 --partition=<long partition> --time=12:00:00 run_measure_compute_needs.sbatch
sbatch --array=3-20,24-167 run_measure_compute_needs.sbatch
$TWINFER_PYTHON measure_compute_needs.py collect
$TWINFER_PYTHON ../plot_code/plot_compute_needs.py
```

Data: `$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/compute_needs/`. Figure: `$TWINFER_PROJECT_ROOT/final_plots/supplementary_analysis/compute_needs/`.
