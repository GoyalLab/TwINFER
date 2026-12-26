# extended_figures / comparison_fan_in

Box plots across motifs: the cross-time correlation rho_dag, the direction z-score z_rho_dag_minus_rho_s and z_rho_Delta for the regulated mutual, fan-in, feed-forward and fan-out triplets (gene 1 = Z, 2 = X, 3 = Y), and for the two-gene networks X -> Y and X <-> Y. 100 systems of 12,000 clones, t1 = 1 h, t2 = 20 h.

## Code

| Script | Does |
|---|---|
| `analysis_code/score_fan_in.py` | Twin and cross-time z-scores of the fan-in motif (1 -> 3, 2 -> 3), scored exactly as the identifying_motifs motifs (same analysis code). |
| `analysis_code/score_two_gene_networks.py` | Direction z-scores of the two-gene networks X -> Y and X <-> Y (the simulations of `causal_direction_inference`) → `analysis_data/direction_scores_two_gene_networks_12k.csv`. |
| `plot_code/plot_comparison_fan_in.py` | `rho_cross_motifs.pdf`, `z_rho_dag_minus_rho_s_motifs.pdf`, `z_rho_Delta_motifs.pdf` (and `.png`) in `final_plots/extended_figures/comparison_fan_in/`; the plotted values go to `final_figure_data/extended_figures/comparison_fan_in/plot_data/comparison_fan_in_plot_data.csv`. No analysis is done here. |

The plot script reads existing tables: the identifying_motifs motifs (`identifying_motifs`), the two-gene networks (`causal_direction_inference`; their direction z-scores from `analysis_code/score_two_gene_networks.py`) and the fan-in scores of `analysis_code/score_fan_in.py`. The fan-in systems themselves are simulated with the identifying_motifs simulation code (see below).

```bash
source env.sh                                 # from the repository root
python paper_analysis/extended_figures/comparison_fan_in/plot_code/plot_comparison_fan_in.py
```

## Simulating and scoring the fan-in systems

The fan-in motif (1 -> 3, 2 -> 3) is not one of the identifying_motifs motifs. Its 100 systems of 12,000 clones are made by the **identifying_motifs simulation code**
(`paper_analysis/identifying_motifs/simulation_code/simulate_systems.py`, same model as the identifying_motifs motifs: parameter row 0 for every gene,
6,000 h burn-in, twins for 48 h after division sampled hourly, additive model) run with a different settings file (the launcher passes its absolute path):

| File (`extended_figures/comparison_fan_in/simulation_code/`) | Role |
|---|---|
| `fan_in_settings.json` | the settings to edit: `input_dir` (the identifying_motifs `input_folder`, which holds `connectivity_matrix_fan_in.txt`), `output_dir` (default `final_figure_data/extended_figures/comparison_fan_in/simulation_data/fan_in_12k`), `n_cells`, `n_systems`, `systems_per_task`, `workers`, `cores_per_worker` |
| `run_simulate_fan_in_12k_systems.sbatch` | SLURM array of 34 tasks (blocks of 3 systems), 48 cores, 64 GB, 6 h each; about 2,700 CPU-hours in total and 8 GB of disk; set `--account`/`--partition` first |

```bash
source env.sh                                 # from the repository root
# 1. simulate (edit fan_in_settings.json first); a resubmitted task skips the systems it already finished
sbatch paper_analysis/extended_figures/comparison_fan_in/simulation_code/run_simulate_fan_in_12k_systems.sbatch
# 2. score the fan-in systems with the identifying_motifs analysis (reads <output_dir>/fan_in.tar.gz; writes final_figure_data/extended_figures/comparison_fan_in/analysis_data/twin_cross_correlation_z_scores_fan_in_12k.csv; settings in score_fan_in_settings.json)
python paper_analysis/extended_figures/comparison_fan_in/analysis_code/score_fan_in.py
# 3. direction z-scores of the two-gene networks (about 5 minutes with 3 processes)
python paper_analysis/extended_figures/comparison_fan_in/analysis_code/score_two_gene_networks.py --jobs 3
# 4. plot
python paper_analysis/extended_figures/comparison_fan_in/plot_code/plot_comparison_fan_in.py
```

