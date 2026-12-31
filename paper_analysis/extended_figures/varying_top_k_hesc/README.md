# extended_figures / varying_top_k_hesc

Direction of the top-K calls of GRNBoost2, GENIE3 and SCODE (TF -> target vs target -> TF) in the hESC endoderm data (15 h), for different numbers of calls K, with TwINFER's calls as reference.

## Code

| Script | Does |
|---|---|
| `analysis_code/top_k_vs_standins.py` | Share of calls TF -> target among the top K (K = 10 ... all) of GRNBoost2, GENIE3 and SCODE, against the same share in 1,000 draws of matched stand-in genes. Same design as `hesc_data_analysis/analysis_code/direction_vs_standins.py`, with K set by hand instead of by TwINFER's number of calls. |
| `analysis_code/top_k_curve_vs_standins.py` | The same share at every K from 1 to 1,000 (curves). Reads the "all" values written by `top_k_vs_standins.py`, so run that first. |
| `plot_code/plot_top_k_curve.py` | `top_k_curve.pdf` / `.png`: fraction TF -> target among the top K, dashed lines at the number of TwINFER calls (BH 0.05) and at their share TF -> target. |

## Run

```bash
source env.sh                                 # from the repository root
$TWINFER_PYTHON paper_analysis/hesc_data_analysis/analysis_code/link_inputs.py      # inputs, as for the hESC figures
$TWINFER_PYTHON paper_analysis/extended_figures/varying_top_k_hesc/analysis_code/top_k_vs_standins.py
$TWINFER_PYTHON paper_analysis/extended_figures/varying_top_k_hesc/analysis_code/top_k_curve_vs_standins.py
$TWINFER_PYTHON paper_analysis/extended_figures/varying_top_k_hesc/plot_code/plot_top_k_curve.py
```

Inputs: `final_figure_data/hesc_data_analysis/input_folder` (the all-gene fits of the hESC analysis). Outputs: `final_figure_data/extended_figures/varying_top_k_hesc/{analysis_data,plot_data}/` and `final_plots/extended_figures/varying_top_k_hesc/`.
