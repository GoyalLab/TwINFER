# Synthetic networks

67 small networks with known edges, 10 simulations of 12,000 clones (twin pairs) each.

| Set | Networks |
|---|---|
| `six_gene_random_networks` | 15 random networks of 6 genes: 5, 9 or 13 activating edges; 9 repressing edges; 9 edges of both signs (3 networks each) |
| `cycle_chain_autoreg_networks` | 48 networks of 6 or 10 genes with one cycle, half of the edges activating, without or with self-regulation (16 types, 3 networks each) |
| `cycle_networks` | single activating cycles of 3, 4, 5 and 6 genes |

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `generating_networks.ipynb` | makes the networks (signed matrices, rows = regulators, columns = targets) |
| | `simulate_synthetic_networks.py`, `.sbatch`, `simulation_settings.json` | simulates them |
| `analysis_code/` | `run_analysis.py`, `.sbatch`, `analysis_settings.json` | runs the analysis step by step |
| | `run_twinfer.py`, `build_beeline_inputs.py` | TwINFER scores; the same cells as input for the other methods |
| | `compute_metrics.py`, `compute_metrics_signed.py` | AUPRC and top-k F1 of every method |
| `plot_code/` | `plot_radar_synthetic_networks.py` | radar plots per network type |
| | `plot_inferred_network.py` | one network (`grn_n10_e10_c5_a0_pos50_network1`) inferred by co-expression, TwINFER and the best other method, next to the true one |
| | `plot_ground_truth_synthetic.py`, `plot_ground_truth_small.py` | the true networks, one panel per network |
| | `plot_ground_truth_sheets_labelled.py` | overview of all true networks in one PDF, with gene names (`ground_truth_sheets_labelled/`) |

## Run

```bash
source env.sh                                              # from the repository root
S=paper_analysis/benchmarks/synthetic_network
sbatch $S/simulation_code/run_simulate_synthetic_networks.sbatch
sbatch $S/analysis_code/run_analysis.sbatch prepare          # TwINFER scores, inputs of the other methods, co-expression
# then the other methods: paper_analysis/benchmarks/beeline/README.md
sbatch $S/analysis_code/run_analysis.sbatch metrics
sbatch $S/analysis_code/run_analysis.sbatch metrics_extra    # signed and undirected two-time scores
sbatch $S/analysis_code/run_analysis.sbatch nonedge          # co-expressed pairs without a true edge
```

Data are in `$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/`, plots in `$TWINFER_PROJECT_ROOT/final_plots/benchmarks/`.
