# simulation_code: causal_direction_inference

Two-gene simulations behind the six scenarios of this figure. Each scenario has 100 systems of 12,000 clones,
stored as `<output_dir>/<scenario>.tar.gz` (members `<scenario>/system_<k>.csv`), the layout the analysis reads.

| Scenario | Network | Simulated by |
|---|---|---|
| `A_B` | no interaction | `heterogeneity_vs_regulation/simulation_code/` (linked into this figure's output folder) |
| `A_to_B` | A → B | the same |
| `A_rep_B` | A ⊣ B | this folder |
| `A_and_B_both_repress` | A ⊣ B, B ⊣ A | this folder |
| `A_rep_B_B_to_A` | A ⊣ B, B → A | this folder |
| `A_and_B` | A → B, B → A | this folder |

| File | Role |
|---|---|
| `simulation_settings.json` | The settings to edit: input folder, output folder, the heterogeneity_vs_regulation output folder (for A_B and A_to_B), clones per system, systems per scenario, systems per SLURM task, workers and cores |
| `simulation_configs.py` | The model of the four scenarios simulated here (`get_base_configs`) |
| `simulate_systems.py` | Simulates the systems of one SLURM task, packs a scenario's archive when its last system is done, and links the heterogeneity_vs_regulation archives |
| `run_simulate_systems.sbatch` | SLURM array of all 40 tasks (4 scenarios x 10 blocks of 10 systems); compute and disk in its header |

Model: 1,500 h burn-in, twins simulated for 48 h after division and sampled hourly, additive model. Parameter rows of
`simulation_example_input_data/median_parameter.csv` (in the repository root, with the connectivity matrices):
- row 4 (k_add 0.8, repression): A ⊣ B, and A ⊣ B, B ⊣ A;
- row 5 (k_add 6 on gene 1, 0.8 on gene 2): A ⊣ B, B → A;
- row 0 (k_add 6, activation): A → B, B → A.

## Running

```bash
# edit simulation_settings.json, then
sbatch paper_analysis/causal_direction_inference/simulation_code/run_simulate_systems.sbatch
# and the heterogeneity_vs_regulation simulations (A_B, A_to_B): paper_analysis/heterogeneity_vs_regulation/simulation_code/run_simulate_systems.sbatch
```

Each task writes its systems to `<output_dir>/staging/<scenario>/system_<k>.csv` (kept) and skips systems that are already there, so a
stopped task can be resubmitted. The task that finishes the last system of a scenario writes `<scenario>.tar.gz` and `manifest_<scenario>.csv`.
Every task also links `A_B.tar.gz` and `A_to_B.tar.gz` from the heterogeneity_vs_regulation output folder once they exist; if the heterogeneity_vs_regulation run finishes later,
resubmit any one task: it skips the finished systems and the finished archive and adds the links.
