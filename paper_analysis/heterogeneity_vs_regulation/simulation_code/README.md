# simulation_code: heterogeneity_vs_regulation

Simulations behind the scenarios of this figure. Two genes with no link (X,Y) or with X activating Y (X → Y), in a single state or in two states.

Every configuration has 100 replicates of 12,000 clones (the budget of the two-time-point design: 3,000 twin clones at t1, 3,000 at t2, 6,000 cross clones). The replicates are stored in one archive per configuration,
`<output_dir>/<configuration>.tar.gz`, with members `<configuration>/replicate_<k>.csv`; this is the layout the analysis reads.

**`replicate` has two meanings.** In the archives, their manifests and all result tables, the replicate is the number of the simulation (0-99).
Inside a simulation file, the column `replicate` is the twin: 1 or 2, the two sister cells of the clone `clone_id`.

## Files

| File | Role |
|---|---|
| `simulation_settings.json` | The settings to edit: input folder, output folder, clones per replicate, replicates per configuration, replicates per SLURM task, workers and cores |
| `simulation_configs.py` | The model of the six configurations (`get_base_configs`) |
| `simulate_replicates.py` | Simulates the replicates of one SLURM task and packs a configuration's archive when its last replicate is done |
| `run_simulate_replicates.sbatch` | SLURM array of all 60 tasks (6 configurations x 10 blocks of 10 replicates); compute and disk in its header |

Configurations: X_Y, X_Y_low_k_on, X_Y_high_k_on, X_to_Y, X_to_Y_low_k_on, X_to_Y_high_k_on.
- A single-state scenario is one X_Y or X_to_Y replicate.
- A two-state scenario combines a low_k_on and a high_k_on replicate of the same number (half the twin pairs of each, done in the analysis).

Model: 1,000 h burn-in; twins simulated for 48 h after division and sampled hourly; additive model for several regulators. Gene parameters
from `median_parameter.csv`:
- single state: rows 0 and 1 (k_on 0.66);
- low_k_on: row 2 (k_on 0.12);
- high_k_on: row 3 (k_on 1.66).

## Inputs

`simulation_example_input_data/` in the repository root (`input_dir` in the settings file); nothing has to be copied:
- connectivity matrices `connectivity_matrix_2_gene_no_interaction.txt`, `connectivity_matrix_X_Y.txt`, `connectivity_matrix_X_to_Y.txt`;
- parameter sheet `median_parameter.csv`. Rows 0-3 are used.

## Running

```bash
# edit simulation_settings.json, then (from the repository root, after source env.sh)
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_replicates.sbatch
```

Each task writes its replicates to `<output_dir>/staging/<configuration>/replicate_<k>.csv` (kept) and skips replicates that are already there, so
a stopped task can be resubmitted. The task that finishes the last replicate of a configuration writes `<configuration>.tar.gz` and
`manifest_<configuration>.csv`. Then run the analysis with `--simulation-dir` set to `output_dir`.
