# twinfer.simulation

Stochastic simulation (Gillespie algorithm) of gene expression on a regulatory network. Each gene has a promoter that switches on and off, mRNA and protein; regulators change the promoter activation rate of their targets. A population of cells is simulated to steady state (burn-in), every cell divides into two sisters (twins), and the twins are followed after division. By default both sisters start from an exact copy of their mother's state (promoters and molecule counts); with `divide_binomial` the molecules are split between the sisters binomially.

| Module | Simulates |
|---|---|
| `gillespie_simulations.py` | The standard simulation. Run from the command line (`python3 -m twinfer.simulation.gillespie_simulations --help`) or call `process_param_set`. |
| `gillespie_drift.py` | The same for two genes (no edge or gene_1 -> gene_2) whose promoter activation rates (k_on) ramp linearly after division, half of the clones to a low and half to a high level. K follows the current mean protein. |
| `sample_cells.py` | Not a simulation: `sample_cells_once` keeps one measurement per cell for an analysis with two time points, as in an experiment. |
| `pulse_and_oscillation_variants/` | Two variants of the standard simulation, see below. |

**Inputs**

* a connectivity matrix: a text file with one row and one column per gene, `matrix[i, j]` = effect of gene i on gene j (positive = activation, negative = repression, 0 = no link);
* a parameter sheet: one row per gene with the promoter switching rates, production rates and half-lives of mRNA and protein, and the regulation parameters.

To simulate many parameter sets, the command line reads two more columns of the parameter sheet: `pair_id` (number of the parameter set) and `gene_id` (1, 2, ... = the gene's position in the connectivity matrix). `--row_to_start` and `--row_to_end` are `pair_id` values. A set needs one row per gene of the network; sets with too few rows are skipped with a warning, or stop the run with an error if no set can be simulated. A set that is already in the output folder is skipped, and reported, if the network name, the number of cells, the seed and the other settings are the same.

Examples of both are in [`simulation_example_input_data/`](../../../simulation_example_input_data/): `median_parameter.csv` has six parameter sets (`pair_id` 0-5) for two genes. `process_param_set` takes row numbers instead, for example `[0, 0]`, and does not use the two columns.

**Output**: a table with one row per cell and time point: `cell_id`, `time_step` (hours after division), `<gene>_mRNA`, `<gene>_protein`, `replicate` (1 or 2 = which sister), `clone_id` (the twin pair). This is the input of `twinfer.inference.coexpression_decomposition_z_scores.infer_with_twinfer` for one time point; for two time points, pass it through `sample_cells_once` first. An example is in [`simulation_example_output_data/`](../../../simulation_example_output_data/).

## Pulse and oscillation variants

The folder [`pulse_and_oscillation_variants/`](pulse_and_oscillation_variants/) holds two variants of `gillespie_simulations.py`. Each changes one rate and calls the standard simulation for everything else, so both accept the same settings (`base_config`), except `log_pi_on` and `pop0_mat`.

| Module | What changes |
|---|---|
| `gillespie_pulse.py` | In half of the clones, k_on of the chosen genes rises to `pulse_factor` times its value and falls back once, over `pulse_duration` hours from `pulse_start`. |
| `gillespie_oscillations.py` | The transcription rate of every gene oscillates with a period of 38 h. The cells can share one phase or not (`phi_scenario`), twins can be shifted at the division (`dephase_twins`), and cells can divide at different times (`async_division`). The parameter sheet needs a column `A`, the amplitude of each gene. |
| `common.py` | Steps used by both. |

Call `process_param_set(rows, label, base_config)`, or put the settings and `rows_to_use` in a JSON file and run `python3 -m twinfer.simulation.pulse_and_oscillation_variants.gillespie_pulse settings.json`. The settings of each variant are listed in the docstring of its `process_param_set`.
