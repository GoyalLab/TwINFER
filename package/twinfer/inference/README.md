# twinfer.inference

| Module | Contents |
|---|---|
| `coexpression_decomposition_z_scores.py` | **The TwINFER inference.** `infer_with_twinfer` scores gene pairs from clones of any size (twin pairs included), at one or two time points: the z-scores `z_rho` (expression correlation), `z_rho_s` (twin-shared part) and `z_rho_Delta` (twin-difference correlation), the inference scenario (1 no regulation, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity), and, with two time points, the direction from the twin cross-correlation of sisters. `classify_inference_scenario` assigns the scenario from any three z-scores; with many pairs, the z-scores are tested with Benjamini-Hochberg (`q_values_of_z_rho`, `q_values_of_z_rho_s`, `q_values_of_z_rho_Delta`). |
| `analytical_z_scores.py` | Everything that comes from a formula: the correlations, their standard deviations and z-scores, for twin pairs (`twin_stats`) and for clones of any size (`clone_twin_stats_matrix`), and the twin cross-correlation. The text at the top of the file gives every formula. |
| `numerical_z_scores.py` | Everything found by repeating a calculation: shuffles (p-value of rho_Delta when few clones contribute), the jackknife z-score of \|rho_dag\| − \|rho_s\| (`twin_cross_correlation_jackknife`, `twin_cross_correlation_jackknife_twin_pairs`; used in [causal_direction_inference](../../../paper_analysis/causal_direction_inference/)) and the bootstrap of rho_s without a shared state, for clones of any size (`bootstrap_rho_s`; [example](../../../paper_analysis/extended_figures/null_distribution_plots/)). |

Example (see the [tutorials](../../../tutorials/)):

```python
from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once

result = infer_with_twinfer(table, ["gene_1_mRNA", "gene_2_mRNA"], time_points=[20])     # one time point
result = infer_with_twinfer(sample_cells_once(table, [1, 20]), genes, time_points=[1, 20])   # simulated twins at two times: adds the direction
result = infer_with_twinfer(cells, genes, regulators=tfs, targets=genes)                # real data: one row per cell with clone_id
result = infer_with_twinfer(cells, genes, method="numerical", n_draws=1000)             # z-scores from shuffles and a bootstrap
```

Which pairs are scored (`regulators` and `targets`: one time point only):

| Given | Pairs |
|---|---|
| neither | every pair of `genes`, once |
| `regulators` | each regulator with every gene in `genes` |
| `regulators` and `targets` | each regulator with each target |

A gene is never paired with itself, and two genes that are in both lists are scored once: these scores have no direction.

Analytical or numerical z-scores (`method`): both divide a correlation by its standard deviation without the effect.

| z-score | `"analytical"` (default) | `"numerical"` |
|---|---|---|
| `z_rho` | formula | gene Y shuffled between clones of the same size, the cells of a clone stay together |
| `z_rho_s` | formula | bootstrap of the clones, weighted so that rho_s is 0 |
| `z_rho_Delta` | formula | gene Y shuffled among the cells of each clone |
| `z_rho_dag_xy`, `z_rho_dag_yx` | formula | the clones at the second time shuffled against those at the first |
| `z_rho_dag_minus_rho_s_xy`, `z_rho_dag_minus_rho_s_yx` | always numerical (jackknife) | the same |

The numerical z-scores are slow and meant for checking a few gene pairs. For genes detected in few cells the bootstrap of `z_rho_s` is unreliable: its standard deviation can be too small.
