# parameter_scan

How well do the three z-scores work across parameter space? For each of four two-gene networks, 25,000 parameter sets (Latin hypercube over promoter switching, production and half-lives of mRNA and protein, and the regulation strength) were simulated with 6,000 twin pairs:

| topology | network |
|---|---|
| `A_B` (X Y) | no link |
| `A_to_B` (X → Y) | gene 1 activates gene 2 |
| `A_and_B` (X ↔ Y) | gene 1 and gene 2 regulate each other |
| `A_rep_B` (X ⊣ Y) | gene 1 represses gene 2 |

Each simulation is a **single-state** system. **Two-state** systems combine 3,000 twin pairs of one simulation with 3,000 twin pairs of another simulation of the same topology whose protein levels differ (Brunner-Munzel p < 0.01 for both genes). All systems are scored 20 hours after division from 3,000 twin pairs at t2 (the first 3,000 of a fixed random order of the clones; for two states, of the 6,000 combined twin pairs); the z-scores are then compared between classes with ROC curves, and the cross-time z-scores of all clones (one sister at 1 h, the other at 20 h) give the direction ROC:

* `z_rho`: regulation, or several states, against no regulation in a single state;
* `z_rho_s`: two states against a single state (with a random-pair control in which the twin structure is broken);
* `z_rho_Delta`: regulation against no regulation, also among two-state systems.

## Code

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `parameter_generation_for_simulation.ipynb` | the two parameter sheets (25,000 sets × 3 genes; activation and repression) |
| | `run_gillespie_A_B.sh`, `run_gillespie_A_to_B.sh`, `run_gillespie_A_and_B.sh`, `run_gillespie_A_rep_B.sh` | SLURM arrays, one simulation per parameter set |
| | `extract_minimal_scan_data.py` | reduces each simulation to time steps 1 and 20 and the 7 columns the analysis reads |
| | `README.md` | all simulation settings |
| `analysis_code/` | `twin_covariance_decomposition_z_scores.py` | z-scores of every single-state and two-state system. `--n-twins 3000` scores 3,000 twin pairs at t2; `--direction` adds the cross-time z-scores `z_dag_xy`, `z_dag_yx`; `--break-twins` is the random-pair control. Output names follow the options: `twin_covariance_decomposition_z_scores[_random_pairs][_3000_twins][_direction].csv` |
| | `roc_of_z_scores.py` | ROC curves and AUROC of the three z-scores → `plot_data/roc_curves.csv`, `roc_summary.csv` |
| | `roc_of_direction_z_scores.py` | ROC of the true against the opposite direction (single-state systems with \|z_rho\| > 1.96 and \|z_rho_s\| < 1.96; `--system two_state` for the two-state systems, suffix `_two_states`) → `plot_data/direction_roc_curves*.csv`, `direction_roc_summary*.csv` |
| `plot_code/` | `plot_roc_panels.py` | `roc_row.pdf` (the five panels in one row) and one PDF per panel: `roc_regulation_vs_scenario_1.pdf`, `roc_multiple_states_vs_scenario_1.pdf`, `roc_multiple_states_vs_single_state.pdf`, `roc_two_states_regulation.pdf`, `roc_direction.pdf`, plus `roc_direction_two_states.pdf` |

## Run

Data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/parameter_scan/` (`input_folder/`, `simulation_data/`, `analysis_data/`, `plot_data/`); plots go to `$TWINFER_PROJECT_ROOT/final_plots/parameter_scan/`. Every script accepts other paths as arguments (see its header).

```bash
source env.sh                                  # from the repository root, after editing section A of env.sh (see the README of paper_analysis)
P=paper_analysis/parameter_scan

# 1. simulations (SLURM, 42 tasks of 600 parameter sets per topology), then the minimal format
sbatch $P/simulation_code/run_gillespie_A_to_B.sh                  # and the other three topologies
python $P/simulation_code/extract_minimal_scan_data.py <simulation folder> <minimal folder>

# 2. z-scores (--jobs sets the number of processes)
python $P/analysis_code/twin_covariance_decomposition_z_scores.py --jobs 32 --n-twins 3000 --direction                  # twin pairs
python $P/analysis_code/twin_covariance_decomposition_z_scores.py --jobs 32 --n-twins 3000 --break-twins                # random-pair control
python $P/analysis_code/twin_covariance_decomposition_z_scores.py --jobs 32 --n-twins 3000 --direction --break-twins     # random-pair control of the direction ROC

# 3. ROC data, then the plots
python $P/analysis_code/roc_of_z_scores.py
python $P/analysis_code/roc_of_direction_z_scores.py
python $P/analysis_code/roc_of_direction_z_scores.py --system two_state
python $P/plot_code/plot_roc_panels.py
```
