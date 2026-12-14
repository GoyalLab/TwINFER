# extended_figures / capture_thinning

## Code

| Script | Does |
|---|---|
| `analysis_code/run_score_capture_libsize.sbatch` | SLURM / shell launcher |
| `analysis_code/run_score_capture_thinning.sbatch` | SLURM / shell launcher |
| `analysis_code/score_capture_libsize.py` | Cell-level capture factor with a real library-size normalisation (log1p CP10k over many genes) instead of the ideal division by the known factor s_cell (score_capture_thinning.py, conditions *_norm). |
| `analysis_code/score_capture_thinning.py` | Capture thinning and cell-level capture variation of the Figure 2, 3 and 4 simulations: score the stored 12,000-clone systems after changing the mRNA counts the way sequencing would, and see how the z-scores shift. |
| `plot_code/plot_capture_thinning.py` | Distribution plots: how the z-scores of Figures 2, 3 and 4 shift under capture thinning and a cell-level capture factor. |
| `plot_code/plot_fig2_capture_paper.py` | Paper-style box plots: how capture variation and CP10k normalisation change the Figure 2 z-scores (heterogeneity_vs_regulation). |
| `plot_code/plot_mrna_distributions.py` | Per-cell mRNA count distributions of the Figure 2, 3 and 4 simulations under the capture conditions of score_capture_thinning.py. |

## plot_capture_thinning.py

* **Input**: the tables of score_capture_thinning.py in --data-dir (fig<F>_<condition>.csv).
* **Usage**: python plot_capture_thinning.py [--data-dir DIR] [--out-dir DIR]

## plot_fig2_capture_paper.py

* **Produces**: z_rho_capture.pdf, z_rho_s_capture.pdf, z_rho_delta_capture.pdf (one PDF per statistic, WIDTH_PT wide including all text).
**Inputs**

```
<data-dir>/fig2_none.csv, fig2_both_p0.5_cv0.3.csv, fig2_both_p0.5_cv0.3_lib1000.csv
(score_capture_thinning.py and score_capture_libsize.py; columns scenario, rep, N, z_rho, z_rho_s, z_rho_Delta). No analysis here.
```

* **Plot data**: <plot-data-dir>/fig2_capture_plot_data.csv (scenario, condition, rep, statistic, value): the plotted values.
* **Usage**: python plot_fig2_capture_paper.py [--data-dir DIR] [--out-dir DIR] [--plot-data-dir DIR]

## plot_mrna_distributions.py

* **Usage**: python plot_mrna_distributions.py [--n-systems 1] [--out-dir DIR]   (single process, login node is fine)

## Run

Inputs are the stored 12,000-clone systems of Figures 2, 3 and 4 (`final_figure_data/<figure>/simulation_data/merged_12k/*.tar.gz`). The tables are written to `$TWINFER_PROJECT_ROOT/analysis_data/capture_thinning_20261129/` and the plots to `$TWINFER_PROJECT_ROOT/final_plots/capture_thinning/` (defaults of the scripts; both can be changed with `--out-dir` / `--data-dir`).

```bash
source env.sh                                 # from the repository root
C=paper_analysis/extended_figures/capture_thinning
# 1. scores after capture thinning / a cell-level capture factor (or sbatch analysis_code/run_score_capture_thinning.sbatch)
python $C/analysis_code/score_capture_thinning.py --jobs 32 --figures 2 3 4 --cv 0.3
# 2. the same with a real library-size normalisation (log1p CP10k) (or sbatch analysis_code/run_score_capture_libsize.sbatch)
python $C/analysis_code/score_capture_libsize.py --jobs 32 --figures 2 3 4
# 3. plots
python $C/plot_code/plot_capture_thinning.py
python $C/plot_code/plot_fig2_capture_paper.py
python $C/plot_code/plot_mrna_distributions.py --n-systems 1
```
