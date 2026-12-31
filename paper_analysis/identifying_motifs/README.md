# identifying_motifs

Figure 2: "Twin cross-correlations distinguish between triplet motifs".

Three genes in three motifs (regulator → target):

| Motif | Edges | Connectivity matrix |
|---|---|---|
| fan-out | 1 → 2, 1 → 3 | `simulation_example_input_data/connectivity_matrix_fan_out.txt` |
| feed-forward loop | 1 → 2, 1 → 3, 2 → 3 | `simulation_example_input_data/connectivity_matrix_feed_forward.txt` |
| regulated mutual | 1 → 2, 1 → 3, 2 → 3, 3 → 2 | `simulation_example_input_data/connectivity_matrix_mutual_regulation.txt` |

Genes 2 and 3 of the fan-out are correlated without a link between them. The question is whether twin cross-correlations separate this
shared-regulator correlation from a real link (feed-forward, mutual).

**`replicate` has two meanings.** In the archives, their manifests and all result tables, the replicate is the number of the simulation (0-99).
Inside a simulation file, the column `replicate` is the twin: 1 or 2, the two sister cells of the clone `clone_id`.

## Folders

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulation_settings.json` | the settings to edit: input folder, output folder, clones per replicate, replicates per motif, replicates per SLURM task, workers and cores |
| | `simulation_configs.py` | the model of the three motifs: parameter row 0 for every gene, 6,000 h burn-in, twins for 48 h after division sampled hourly, additive model |
| | `simulate_replicates.py`, `run_simulate_replicates.sbatch` | 100 replicates of 12,000 clones per motif, stored as `<motif>.tar.gz`; compute and disk in the launcher header |
| `analysis_code/` | `score_motifs.py` | z-scores and twin cross-correlations of the three gene pairs of every motif and replicate → `analysis_data/twin_cross_correlation_z_scores_motifs.csv` |
| | `twin_cross_correlation_z_scores_motifs.py` | motifs and settings used by the script above |
| `plot_code/` | `plot_z_scores_motifs.py` | `z_rho_and_z_rho_dag_minus_rho_s_XY` and `z_rho_and_z_rho_dag_minus_rho_s_XY_two_panels`: the pair X,Y (genes 2 and 3) of every motif |

The plot script also writes the plotted values to `plot_data/`.

## Data

Under `$TWINFER_PROJECT_ROOT/final_figure_data/identifying_motifs/`:

| Folder | Content |
|---|---|
| `simulation_data/<motif>.tar.gz` | 100 replicates of 12,000 clones per motif |
| `analysis_data/` | the analysis table |
| `plot_data/` | the plotted values |

## Requirements

- Python environment with `twinfer` installed.
- `cp env.sh.example env.sh` in the repository root and set the two lines of its section A (`TWINFER_PROJECT_ROOT`, `TWINFER_PYTHON`).
- Run every command from the repository root after `source env.sh`.
- Only the simulations need a SLURM cluster.

## Quick start: re-make the table and plots from the stored simulations

```bash
source env.sh
PA=paper_analysis/identifying_motifs

# 1. table (100 replicates per motif); this overwrites the stored table
$TWINFER_PYTHON $PA/analysis_code/score_motifs.py --jobs 8

# 2. plots
$TWINFER_PYTHON $PA/plot_code/plot_z_scores_motifs.py
```

To re-make only the plots, skip step 1. The plot script takes `--data`, `--out-dir` and `--plot-data-dir` for other tables or folders.

## From scratch

```bash
source env.sh
PA=paper_analysis/identifying_motifs

# 1. simulations (settings: simulation_code/simulation_settings.json; account and partition: the #SBATCH lines)
sbatch $PA/simulation_code/run_simulate_replicates.sbatch

# 2. table; --simulation-dir is the output_dir of the settings
$TWINFER_PYTHON $PA/analysis_code/score_motifs.py --jobs 8 \
    --simulation-dir $TWINFER_PROJECT_ROOT/final_figure_data/identifying_motifs/simulation_data_regenerated

# 3. plots: as in the quick start
```

## Settings

The analysis uses the same design as causal_direction_inference:
- t1 = 1 h, t2 = 20 h;
- clone split 1 : 1 : 2 (3,000 twin pairs at t1, 3,000 at t2, 6,000 cross pairs), seed 101010 + replicate;
- `exact` variance;
- call threshold |z| > 1.96 without multiple-testing correction.
- `z_rho_dag_minus_rho_s`: (|ρ̂†| − |ρ̂s|) / its jackknife standard error (one clone left out at a time), ρ̂s at t2.
