# supplementary_analysis

Analyses that support the figures of the paper. Set up `env.sh` first, as described in [`paper_analysis/README.md`](../README.md).

| Folder | Shows |
|---|---|
| [`additional_benchmark_methods/`](additional_benchmark_methods/) | More BEELINE methods on the benchmark simulations: LEAP, SCRIBE, GRISLI, GRNVBEM, SINGE, SINCERITIES, SCODE and the default GENIE3 |
| [`compute_needs/`](compute_needs/) | Run time and memory of TwINFER and the methods of the main benchmark |
| [`network_properties/`](network_properties/) | Benchmark scores against network density, cycle length and autoregulation |
| [`coexpression_decomposition_identity_check/`](coexpression_decomposition_identity_check/) | How closely the shared and unshared parts add up to the co-expression in the real datasets |
| [`scsgl_densities/`](scsgl_densities/) | SCSGL with edge densities estimated by its authors' resampling approach, against the default densities |
| [`top_pair_z_scores/`](top_pair_z_scores/) | The top TF-gene pairs of 15 real datasets by unshared, shared and total co-expression |

Data: `$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/<folder>/`. Plots: `$TWINFER_PROJECT_ROOT/final_plots/supplementary_analysis/<folder>/`.
Job scripts (`.sbatch`) need your own SLURM account and partition.
