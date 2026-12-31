# `twinfer`

The TwINFER Python package: stochastic simulation of gene regulatory networks with twin (sister-cell) pairs, the co-expression decomposition that separates regulation from cell-state heterogeneity, and network plots. The figure code in `paper_analysis/` and the `tutorials/` import from this package; the package never imports from them.

## Installation

From the repository root, in a Python ≥ 3.12 environment:

```bash
pip install -e package/
```

`-e` (editable) links `package/twinfer/` into the environment, so changes to the code take effect without reinstalling. The dependencies are listed in `pyproject.toml`. Check with `python -c "import twinfer; print(twinfer.__file__)"`.

## Modules

### `twinfer.inference.coexpression_decomposition_z_scores`: inference

| Function | Does |
|---|---|
| `infer_with_twinfer(table, genes, time_points=None, ...)` | Scores gene pairs from clones of any size (a twin pair is a clone of two cells). **One time point**: `z_rho`, `z_rho_s`, `z_rho_Delta`, `inference_scenario`; optional `regulators=`, `targets=`; `method="numerical"` takes the z-scores from shuffles and a bootstrap instead of formulas. **Two time points** (every cell measured at one of them): the same at each time, and the direction from the twin cross-correlation: `z_rho_dag_xy`, `z_rho_dag_yx`, and `z_rho_dag_minus_rho_s_xy`, `_yx`, the z-scores of \|rho_dag\| − \|rho_s\|; `twin_cross_correlation_pairs="all" | "significant_rho" | "regulation"` limits it to all pairs, pairs with significant z_rho, or pairs in scenario 2 or 3. `correction="bh"` (default) uses Benjamini-Hochberg (columns `q_rho`, `q_rho_s`, `q_rho_Delta`), `"none"` the fixed threshold \|z\| > 1.96 for every z-score. |
| `save_result(table, path, settings=None)` | Writes a result table (`.csv`, `.csv.gz`, `.tsv`, `.tsv.gz` or `.parquet`, from the extension). `infer_with_twinfer(..., save_to=path)` uses it and also writes the settings of the call to `<name>_settings.json`. |
| `classify_inference_scenario(z_rho, z_rho_s, z_rho_Delta, z_rho_threshold=1.96, z_rho_s_threshold=1.96, z_rho_Delta_threshold=1.96, correction="none", fdr=0.05)` | Inference scenario 1-4 (no regulation, regulation, regulation + heterogeneity, heterogeneity), tested in the order z_rho, z_rho_s, z_rho_Delta. `correction="bh"` tests z_rho with Benjamini-Hochberg over all pairs given and z_rho_s and z_rho_Delta each with Benjamini-Hochberg over the pairs whose z_rho is significant (q ≤ `fdr`); the thresholds are used with `correction="none"`. |
| `q_values_of_z_rho(z_rho)`, `q_values_of_z_rho_s(z_rho_s, z_rho)`, `q_values_of_z_rho_Delta(z_rho_Delta, z_rho)`, `benjamini_hochberg(p)` | BH q-values (two-sided normal p-values; NaN is not counted as a test). |
| `twin_stats(x, y)` | All statistics of one gene pair from two arrays of shape (N, 2) (sister 1, sister 2). |
| `sister_arrays(table, genes, time_step)` | Turns the long twin table into those (N, 2) arrays. |
| `clone_twin_stats(x, y, clone)`, `clone_twin_stats_matrix(X, Y, clone)` | The clone-size-aware statistics for one pair or for all regulator × target pairs (real data). |

Input tables:

* one time point: one row per cell, `clone_id` and one column per gene (real data: normalised values, e.g. log1p counts per 10,000); with several time points in the table also `time_step`;
* two time points: the same with `time_step`, every cell at one time point only. Clones with at least two cells at a time point give the scores at that time; clones with cells at both give the direction. For a simulation, `sample_cells_once` chooses the measured cells.

The formulas are in `twinfer.inference.analytical_z_scores`; everything found by shuffling, leaving out clones or drawing again is in `twinfer.inference.numerical_z_scores`.

### `twinfer.plotting.network_plots`: network figures

| Function | Does |
|---|---|
| `network_from_scenarios(result, ...)` | Turns the output of `infer_with_twinfer` into the inputs of `plot_grn`: scenario 2 solid, scenarios 3 and 4 dashed (cell-state heterogeneity), scenario 4 without direction; directions by `pair_directions` when two time points were used (both directions possible in scenario 2), otherwise no direction; edge colour = `weight` (default `z_rho_dag` of the drawn direction with two time points, `z_rho_Delta` with one); a directed edge is an arrow or a bar by the sign of its `z_rho_dag`. Returns `(plot_kwargs, edges)`. |
| `plot_grn(matrix, node_labels=None, ..., edge_styles=None, undirected_edges=None)` | Draws a signed, weighted directed network (`matrix[i, j]` = effect of node i on node j: positive = arrow, negative = bar). `edge_styles` sets a line style per edge, `undirected_edges` draws plain lines, `edge_signs` sets arrow or bar apart from the colour. |

### `twinfer.simulation`: stochastic simulation

| Module | Simulates |
|---|---|
| `gillespie_simulations` | Gene expression on a regulatory network (promoter switching, mRNA, protein; Gillespie algorithm), a burn-in, cell division into twin pairs, and the twins' expression over time. Run as `python3 -m twinfer.simulation.gillespie_simulations --help` or call `process_param_set`. Inputs: a connectivity matrix (`matrix[i, j]` = effect of gene i on gene j) and a parameter sheet, see `simulation_example_input_data/`. |
| `sample_cells` | `sample_cells_once(table, time_points, split=(1, 1, 2), seed=101010)` keeps one measurement per simulated cell for two time points: twin pairs at the first time, twin pairs at the second time and pairs with one sister at each. |
| `gillespie_drift` | The same for two genes (no edge or gene_1 -> gene_2) whose promoter activation rates (k_on) ramp linearly after division, half of the clones to a low and half to a high level. K follows the current mean protein. |
| `pulse_and_oscillation_variants` | The same with a promoter activation rate that is raised for a short time (`gillespie_pulse`) or oscillates (`gillespie_oscillations`). |

### `twinfer.utils`

`paths` (repository and project folders, read from `TWINFER_PROJECT_ROOT`).

### `twinfer.utils.ranked_edges`: ranked lists

`ranked_edge_lists(result, scores=None, time=None, top=None)` ranks the gene pairs of an `infer_with_twinfer` result by |z_rho_s| (shared state) and by |z_rho_Delta| (regulation), among the pairs whose z_rho is significant (q_rho ≤ 0.05 when present, else \|z_rho\| > 1.96). Returns one table per score with a `rank` column. When the result has two time points it adds a third list, `z_rho_dag`: one row per direction found by `pair_directions`, source → target, ranked by \|z_rho_dag\| of that direction. Each direction is tested on its own, so mutual regulation gives two rows: in scenario 2 (regulation) by \|z_rho_dag\| > 1.96, in scenario 3 (regulation + a shared state, which correlates both directions) by `z_rho_dag_minus_rho_s` > 1.96. A pair in scenario 4 (heterogeneity) never gets a direction. If neither passes, there is one row with `directed` False. `network_from_scenarios` draws the same directions.

## Environments

* `environment.yml`: conda environment used for development (simulation, inference, plotting).
* `grnboost_env.yml`: separate environment for the GRNBoost2 comparison (older numpy / pandas / scipy pins).

## Tests

```bash
cd package
python3 -m unittest discover -t . -s tests
```

The tests use the example data of the repository and take about a minute. They check the scores of the example simulation, that analytical and numerical z-scores agree, that wrong input is rejected, the simulators, and the network figures. GitHub runs them on every push and pull request.
