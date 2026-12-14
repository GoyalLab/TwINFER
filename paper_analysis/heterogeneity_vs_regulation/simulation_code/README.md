# simulation_code: heterogeneity_vs_regulation

Simulations behind the scenarios of this figure. Two genes with no link (A,B) or with A activating B (A → B), in a single state or in two states.

Every configuration has 100 systems of 12,000 clones (the budget of the two-time-point design: 3,000 twin clones at t1, 3,000 at t2, 6,000 cross clones). The systems are stored in one archive per configuration,
`<output_dir>/<configuration>.tar.gz`, with members `<configuration>/system_<k>.csv`; this is the layout the analysis reads.

## Files

| File | Role |
|---|---|
| `simulation_settings.json` | The settings to edit: input folder, output folder, clones per system, systems per configuration, systems per SLURM task, workers and cores |
| `simulation_configs.py` | The model of the six configurations (`get_base_configs`) |
| `simulate_12k_systems.py` | Simulates the systems of one SLURM task and packs a configuration's archive when its last system is done |
| `run_simulate_12k_systems.sbatch` | SLURM array of all 60 tasks (6 configurations x 10 blocks of 10 systems); compute and disk in its header |

Configurations: A_B, A_B_low_k_on, A_B_high_k_on, A_to_B, A_to_B_low_k_on, A_to_B_high_k_on.
- A single-state scenario is one A_B or A_to_B system.
- A two-state scenario combines a low_k_on and a high_k_on system of the same number (half the twin pairs of each, done in the analysis).

Model: 1,000 h burn-in; twins simulated for 48 h after division and sampled hourly; additive model for several regulators. Gene parameters
from `median_parameter.csv`:
- single state: rows 0 and 1 (k_on 0.66);
- low_k_on: row 2 (k_on 0.12);
- high_k_on: row 3 (k_on 1.66).

## Inputs

`final_figure_data/heterogeneity_vs_regulation/input_folder/` (`input_dir` in the settings files):
- connectivity matrices `connectivity_matrix_2_gene_no_interaction.txt`, `connectivity_matrix_A_B.txt`, `connectivity_matrix_A_to_B.txt`;
- parameter sheet `median_parameter.csv`. Its rows 0-3 are the same as in `simulation_example_input_data/median_parameter.csv` of this repository.

## Running

```bash
# edit simulation_settings.json, then (from the repository root, after source env.sh)
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_12k_systems.sbatch
```

Each task writes its systems to `<output_dir>/staging/<configuration>/system_<k>.csv` (kept) and skips systems that are already there, so
a stopped task can be resubmitted. The task that finishes the last system of a configuration writes `<configuration>.tar.gz` and
`manifest_<configuration>.csv`. Then run the analysis with `--simulation-dir` set to the folder that contains `output_dir` (`output_dir` itself is named `merged_12k`).
