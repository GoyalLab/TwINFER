# simulation_code: causal_direction_inference

Two-gene simulations behind the six scenarios of this figure. Each scenario has 100 replicates of 12,000 clones,
stored as `<output_dir>/<scenario>.tar.gz` (members `<scenario>/replicate_<k>.csv`), the layout the analysis reads.

| Scenario | Network | Simulated by |
|---|---|---|
| `X_Y` | no interaction | `heterogeneity_vs_regulation/simulation_code/` (linked into this figure's output folder) |
| `X_to_Y` | X → Y | the same |
| `X_rep_Y` | X ⊣ Y | this folder |
| `X_and_Y_both_repress` | X ⊣ Y, Y ⊣ X | this folder |
| `X_rep_Y_Y_to_X` | X ⊣ Y, Y → X | this folder |
| `X_and_Y` | X → Y, Y → X | this folder |

| File | Role |
|---|---|
| `simulation_settings.json` | The settings to edit: input folder, output folder, the heterogeneity_vs_regulation output folder (for X_Y and X_to_Y), clones per replicate, replicates per scenario, replicates per SLURM task, workers and cores |
| `simulation_configs.py` | The model of the four scenarios simulated here (`get_base_configs`) |
| `simulate_replicates.py` | Simulates the replicates of one SLURM task, packs a scenario's archive when its last replicate is done, and links the heterogeneity_vs_regulation archives |
| `run_simulate_replicates.sbatch` | SLURM array of all 40 tasks (4 scenarios x 10 blocks of 10 replicates); compute and disk in its header |

Model: 1,500 h burn-in, twins simulated for 48 h after division and sampled hourly, additive model. Parameter rows of
`simulation_example_input_data/median_parameter.csv` (in the repository root, with the connectivity matrices):
- row 4 (k_add 0.8, repression): X ⊣ Y, and X ⊣ Y, Y ⊣ X;
- row 5 (k_add 6 on gene 1, 0.8 on gene 2): X ⊣ Y, Y → X;
- row 0 (k_add 6, activation): X → Y, Y → X.

**`replicate` has two meanings.** In the archives, their manifests and all result tables, the replicate is the number of the simulation (0-99).
Inside a simulation file, the column `replicate` is the twin: 1 or 2, the two sister cells of the clone `clone_id`.

## Running

```bash
# edit simulation_settings.json, then
sbatch paper_analysis/causal_direction_inference/simulation_code/run_simulate_replicates.sbatch
# and the heterogeneity_vs_regulation simulations (X_Y, X_to_Y): paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_replicates.sbatch
```

Each task writes its replicates to `<output_dir>/staging/<scenario>/replicate_<k>.csv` (kept) and skips replicates that are already there, so a
stopped task can be resubmitted. The task that finishes the last replicate of a scenario writes `<scenario>.tar.gz` and `manifest_<scenario>.csv`.
Every task also links `X_Y.tar.gz` and `X_to_Y.tar.gz` from the heterogeneity_vs_regulation output folder once they exist; if the heterogeneity_vs_regulation run finishes later,
resubmit any one task: it skips the finished replicates and the finished archive and adds the links.
