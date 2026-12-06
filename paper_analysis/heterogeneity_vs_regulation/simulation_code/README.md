# simulation_code: heterogeneity_vs_regulation

Simulations behind the scenarios of this figure. Two genes with no link (A,B) or with A activating B (A → B), in a single state, in two states,
or drifting into two states after division.

Every configuration has 100 systems of 12,000 clones (= 12,000 twin pairs). The systems are stored in one archive per configuration,
`<output_dir>/<configuration>.tar.gz`, with members `<configuration>/system_<k>.csv`; this is the layout the analysis reads.

## 1. Single-state and two-state scenarios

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

## 2. Drift scenarios (networks A_B and A_to_B); code in `paper_analysis/extended_figures/drift_simulation/simulation_code/`

| File | Role |
|---|---|
| `extended_figures/drift_simulation/simulation_code/drift_settings.json` | The settings to edit (as above) |
| `extended_figures/drift_simulation/simulation_code/simulate_drift_12k_systems.py` | The drift model and the simulation of one SLURM task |
| `extended_figures/drift_simulation/simulation_code/run_simulate_drift_12k_systems.sbatch` | SLURM array of all 20 tasks (2 networks x 10 blocks of 10 systems) |

Model: every system has its own burn-in of 12,000 parent cells (k_on 0.66, 1,000 h). At division, the two sisters of a clone follow the
same path:
- clones with clone_id % 6000 < 3000: k_on of both genes ramps from 0.66 to 0.12;
- the other clones: k_on ramps from 0.66 to 1.66;
- both ramps are linear over 10 h after division.

Each block of 6,000 clones is therefore half low and half high. For A_to_B, the activation threshold (Hill K) of gene 1 → gene 2 follows the
current mean of gene 1 in the branch (updated every 0.05 h). Twins are simulated for 48 h after division and sampled hourly.

## Inputs

`final_figure_data/heterogeneity_vs_regulation/input_folder/` (`input_dir` in the settings files):
- connectivity matrices `connectivity_matrix_2_gene_no_interaction.txt`, `connectivity_matrix_A_B.txt`, `connectivity_matrix_A_to_B.txt`;
- parameter sheet `median_parameter.csv`. Its rows 0-3 are the same as in `simulation_example_input_data/median_parameter.csv` of this repository.

## Running

```bash
# edit simulation_settings.json and extended_figures/drift_simulation/simulation_code/drift_settings.json (same output_dir), then
sbatch paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_12k_systems.sbatch
sbatch paper_analysis/extended_figures/drift_simulation/simulation_code/run_simulate_drift_12k_systems.sbatch
```

Each task writes its systems to `<output_dir>/staging/<configuration>/system_<k>.csv` (kept) and skips systems that are already there, so
a stopped task can be resubmitted. The task that finishes the last system of a configuration writes `<configuration>.tar.gz` and
`manifest_<configuration>.csv`. Then run the analysis with `--simulation-dir` set to the folder that holds `output_dir`.
