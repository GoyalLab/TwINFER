# figure_1_network

Simulation of the 14-gene network of Figure 1: 10 replicates of 12,000 clones. Only the simulation is here; the figure itself is a drawing of the network.

Network (all activations; gene 9 is isolated): 1 → 2, 1 → 3, 2 → 4; 5 → 6, 5 → 7, 6 → 7, 6 → 8; 10 → 11, 11 → 12, 12 → 13, 12 → 14, 13 ↔ 14. The connectivity matrix is `simulation_example_input_data/connectivity_matrix_figure_1_network.txt`.

Model: the identifying_motifs model (`identifying_motifs/simulation_code/simulation_configs.py`): parameter row 0 of `median_parameter.csv` for every gene, 6,000 h burn-in, twins for 48 h after division sampled hourly, additive model. The activation constants K are fixed values listed in the script.

## Code

| Script | Does |
|---|---|
| `simulation_code/simulation_settings.json` | the settings to edit: replicates, clones, burn-in, threads, input and output folders |
| `simulation_code/simulate_figure_1_network_12k.py` | simulates one replicate (`python simulate_figure_1_network_12k.py [settings.json] <replicate>`); a finished replicate is skipped when resubmitted |
| `simulation_code/run_simulate_figure_1_network_12k.sbatch` | SLURM array, one replicate per task (`--array=0-9` for all 10), 52 cores, 80 GB, 6 h each; set `--account`/`--partition` first |

```bash
source env.sh                                 # from the repository root
# edit simulation_code/simulation_settings.json first, then
sbatch --array=0-9 paper_analysis/figure_1_network/simulation_code/run_simulate_figure_1_network_12k.sbatch
```

Output: `<output_dir>/replicate_<k>/df_rows_..._ncells_12000_figure_1_network_rep<k>_<id>.csv` (default `output_dir`: `$TWINFER_PROJECT_ROOT/simulation_data/figure_1_network_12k`).
