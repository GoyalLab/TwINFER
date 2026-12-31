# parameter_scan

How well do the three z-scores work across parameter space? For each of four two-gene networks, 25,000 parameter sets (Latin hypercube over promoter switching, production and half-lives of mRNA and protein, and the regulation strength) were simulated with 6,000 twin pairs:

| topology | network |
|---|---|
| `X_Y` (X Y) | no link |
| `X_to_Y` (X → Y) | gene 1 activates gene 2 |
| `X_and_Y` (X ↔ Y) | gene 1 and gene 2 regulate each other |
| `X_rep_Y` (X ⊣ Y) | gene 1 represses gene 2 |

Each simulation is a **single-state** system. **Two-state** systems combine 3,000 twin pairs of one simulation with 3,000 twin pairs of another simulation of the same topology whose protein levels 1 h after division differ (Brunner-Munzel p < 0.01 for both genes). Pairs in which the protein levels of a gene do not overlap at all are not included, because the test is undefined for them. All systems are scored 20 hours after division from 3,000 twin pairs at t2 (the first 3,000 of a fixed random order of the clones; for two states, of the 6,000 combined twin pairs); the z-scores are then compared between classes with ROC curves, and the twin cross-correlation z-scores of all clones (one sister at 1 h, the other at 20 h) give the direction ROC. The 3,000 twin-pair clones are also among the 6,000 clones of the twin cross-correlation z-scores, so the two sets of z-scores share cells.

Classes compared in the ROC curves of the twin z-scores:

* `z_rho`: regulation, or several states, against no regulation in a single state;
* `z_rho_s`: two states against a single state (with a random-pair control in which the twin structure is broken);
* `z_rho_Delta`: regulation against no regulation, also among two-state systems.

In the tables and options of this folder, `system` is the kind of simulated cell population, not a replicate:

| `system` | Meaning |
|---|---|
| `single_state` | one simulation (`file1`; `file2` is empty) |
| `two_state` | twin pairs of two simulations combined (`file1` and `file2`) |

In the simulation files, the column `replicate` is the twin: 1 or 2, the two sister cells of the clone `clone_id`.

## Code

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `parameter_generation_for_simulation.ipynb` | the two parameter sheets (25,000 sets × 3 genes; activation and repression) |
| | `run_gillespie_X_Y.sh`, `run_gillespie_X_to_Y.sh`, `run_gillespie_X_and_Y.sh`, `run_gillespie_X_rep_Y.sh` | SLURM arrays, one simulation per parameter set |
| | `extract_minimal_scan_data.py` | reduces each simulation to time steps 1 and 20 and the 7 columns the analysis reads |
| | `README.md` | all simulation settings |
| `analysis_code/` | `make_two_state_pairs.py` | chooses the pairs of simulations that form the two-state systems, 25,000 per topology. The lists used for the figure are `input_folder/two_state_pairs_<topology>.csv`; the script draws new pairs with the same rule |
| | `twin_coexpression_decomposition_z_scores.py` | z-scores of every single-state and two-state system. `--n-twins 3000` scores 3,000 twin pairs at t2; `--direction` adds the twin cross-correlation z-scores `z_rho_dag_xy`, `z_rho_dag_yx`; `--break-twins` is the random-pair control. Output names follow the options: `twin_coexpression_decomposition_z_scores[_random_pairs][_3000_twins][_direction].csv` |
| | `roc_of_z_scores.py` | ROC curves and AUROC of the three z-scores → `plot_data/roc_curves.csv`, `roc_summary.csv` |
| | `roc_of_direction_z_scores.py` | ROC of the true against the opposite direction (single-state systems with \|z_rho\| > 1.96 and \|z_rho_s\| < 1.96; `--system two_state` for the two-state systems, suffix `_two_states`) → `plot_data/direction_roc_curves*.csv`, `direction_roc_summary*.csv` |
| `plot_code/` | `plot_roc_panels.py` | `roc_row.pdf` (the five panels in one row) and one PDF per panel: `roc_regulation_vs_scenario_1.pdf`, `roc_multiple_states_vs_scenario_1.pdf`, `roc_multiple_states_vs_single_state.pdf`, `roc_two_states_regulation.pdf`, `roc_direction.pdf`, plus `roc_direction_two_states.pdf` |

## Run

Data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/parameter_scan/` (`input_folder/`, `simulation_data/`, `analysis_data/`, `plot_data/`); plots go to `$TWINFER_PROJECT_ROOT/final_plots/parameter_scan/`. Every script accepts other paths as arguments (see its header).

```bash
source env.sh                                  # from the repository root, after editing section A of env.sh (see the README of paper_analysis)
P=paper_analysis/parameter_scan

# 0. parameter sheets: run simulation_code/parameter_generation_for_simulation.ipynb once (skip it if input_folder/ already has the two sheets)

# 1. simulations (SLURM, 42 tasks of 600 parameter sets per topology; set the account and partition in the #SBATCH lines), then the minimal format
sbatch $P/simulation_code/run_gillespie_X_to_Y.sh                  # and the other three topologies
R=$TWINFER_PROJECT_ROOT/final_figure_data/parameter_scan/simulation_data/parameter_scan_raw      # output of the launchers
S=$TWINFER_PROJECT_ROOT/final_figure_data/parameter_scan/simulation_data_regenerated               # a new folder for the minimal files
for T in X_Y X_to_Y X_and_Y X_rep_Y; do
    $TWINFER_PYTHON $P/simulation_code/extract_minimal_scan_data.py $R/$T $S/parameter_scan_minimal/$T
done
ln -s parameter_scan_minimal $S/parameter_scan_complete     # step 2 reads the single-state systems from parameter_scan_complete/ and the pairs from parameter_scan_minimal/

# two-state pairs of the new simulations (the lists in input_folder/ name the simulation files of the figure)
$TWINFER_PYTHON $P/analysis_code/make_two_state_pairs.py --jobs 32 --simulation-dir $S/parameter_scan_minimal --out-dir $S/two_state_pairs

# 2. z-scores (--jobs sets the number of processes). For the stored simulations of the figure, leave out --simulation-dir and --pairs-dir
NEW="--simulation-dir $S --pairs-dir $S/two_state_pairs"
$TWINFER_PYTHON $P/analysis_code/twin_coexpression_decomposition_z_scores.py --jobs 32 --n-twins 3000 --direction $NEW                  # twin pairs
$TWINFER_PYTHON $P/analysis_code/twin_coexpression_decomposition_z_scores.py --jobs 32 --n-twins 3000 --break-twins $NEW                # random-pair control
$TWINFER_PYTHON $P/analysis_code/twin_coexpression_decomposition_z_scores.py --jobs 32 --n-twins 3000 --direction --break-twins $NEW     # random-pair control of the direction ROC

# 3. ROC data, then the plots
$TWINFER_PYTHON $P/analysis_code/roc_of_z_scores.py
$TWINFER_PYTHON $P/analysis_code/roc_of_direction_z_scores.py
$TWINFER_PYTHON $P/analysis_code/roc_of_direction_z_scores.py --system two_state
$TWINFER_PYTHON $P/plot_code/plot_roc_panels.py
```
