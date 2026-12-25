# identifying_motifs

Figure 2: "Twin cross-correlations distinguish between triplet motifs".

Three genes in three motifs (regulator → target):

| Motif | Edges | Connectivity matrix |
|---|---|---|
| fan-out | 1 → 2, 1 → 3 | `final_figure_data/identifying_motifs/input_folder/connectivity_matrix_fan_out.txt` |
| feed-forward loop | 1 → 2, 1 → 3, 2 → 3 | `final_figure_data/identifying_motifs/input_folder/connectivity_matrix_feed_forward.txt` |
| regulated mutual | 1 → 2, 1 → 3, 2 → 3, 3 → 2 | `final_figure_data/identifying_motifs/input_folder/connectivity_matrix_mutual_regulation.txt` |

Genes 2 and 3 of the fan-out are correlated without a link between them. The question is whether twin cross-correlations separate this
shared-regulator correlation from a real link (feed-forward, mutual).

## Folders

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulation_settings.json` | the settings to edit: input folder, output folder, clones per system, systems per motif, systems per SLURM task, workers and cores |
| | `simulation_configs.py` | the model of the three motifs: parameter row 0 for every gene, 6,000 h burn-in, twins for 48 h after division sampled hourly, additive model |
| | `simulate_12k_systems.py`, `run_simulate_12k_systems.sbatch` | 100 systems of 12,000 clones per motif, stored as `<motif>.tar.gz`; compute and disk in the launcher header |
| `analysis_code/` | `twin_cross_correlation_z_scores_motifs_12k.py` | z-scores and cross-time correlations of the three gene pairs of every motif and system → `analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv` |
| | `twin_cross_correlation_z_scores_motifs.py` | motifs, file lookup and settings used by the script above |
| `plot_code/` | `plot_z_scores_motifs.py` | `z_rho_t2`, `z_rho_s_t2`, `z_rho_delta_t2`, `z_dagger`, `z_rho_cross_minus_rho_s`, `z_direction_and_sign`, `z_rho_and_direction_XY`, `z_rho_and_direction_XY_two_panels`, `rho_t2`, `rho_s_t2`, `rho_delta_t2` |
| | `plot_cross_correlation_scores_motifs.py` | `rho_cross`, `rho_cross_minus_rho_s` |
| | `plot_scenario_assignment_motifs.py` | `scenario_assignment_bars` |

Every plot script also writes the plotted values to `plot_data/12k_clones/`.

## Data

Under `$TWINFER_PROJECT_ROOT/final_figure_data/identifying_motifs/`:

| Folder | Content |
|---|---|
| `simulation_data/merged_12k/<motif>.tar.gz` | the stored 12,000-clone systems of the figure. Fan-out: 100 systems, each = two 6,000-clone simulations (system p = replicates 2p and 2p + 1). Feed-forward and mutual: 50 such systems (0-49) |
| `simulation_data/motifs_12k_clones/` | feed-forward and mutual systems 50-99: 12,000-clone simulations |
| `simulation_data/fan_out_6k/`, `feed_forward_mutual_regulation_6k/` | the 6,000-clone simulations the merged systems were made from |
| `analysis_data/` | the analysis table |
| `plot_data/12k_clones/` | the plotted values |

A new run of `simulation_code/` writes all 100 systems of each motif into `<motif>.tar.gz`. The analysis reads a system from the archive
when it is there; for the stored data it reads feed-forward and mutual systems 50-99 from `motifs_12k_clones/`. Which case applies is
decided from the archive's manifest.

## Run

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
source env.sh                                   # from the repository root
M=$TWINFER_PROJECT_ROOT/final_figure_data/identifying_motifs
D=$M/analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv
O=$TWINFER_PROJECT_ROOT/final_plots/identifying_motifs/12k_clones
P=$M/plot_data/12k_clones

# 1. simulations: edit simulation_code/simulation_settings.json, then
sbatch paper_analysis/identifying_motifs/simulation_code/run_simulate_12k_systems.sbatch

# 2. analysis (100 systems per motif; the defaults read the stored data; for a new run add --merged-dir <its output_dir>)
python paper_analysis/identifying_motifs/analysis_code/twin_cross_correlation_z_scores_motifs_12k.py --jobs 16

# 3. plots (the paths must be given: the script defaults point to an earlier 6,000-clone version)
python paper_analysis/identifying_motifs/plot_code/plot_z_scores_motifs.py --data $D --out-dir $O --plot-data-dir $P
python paper_analysis/identifying_motifs/plot_code/plot_cross_correlation_scores_motifs.py --data $D --out-dir $O --plot-data-dir $P
python paper_analysis/identifying_motifs/plot_code/plot_scenario_assignment_motifs.py --data $D --out-dir $O --plot-data-dir $P
```

The analysis uses the same design as causal_direction_inference:
- t1 = 1 h, t2 = 20 h;
- clone split 1 : 1 : 2 (3,000 twin pairs at t1, 3,000 at t2, 6,000 cross pairs), seed 101010 + system;
- `exact` variance;
- call threshold |z| > 1.96 without multiple-testing correction.

`--source replicates` reads the stored 6,000-clone files instead of the archives and gives the same table.
