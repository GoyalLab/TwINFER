# synthetic_network

Simulated networks with a known ground truth, used to compare TwINFER with other network-inference methods. Every simulation has twin pairs: cells are simulated until they reach steady state, then each cell divides into two identical twins that are followed for 48 h (1 h resolution). Regulation is additive on the promoter's k_on, with the benchmark parameters (row 0 of `input_folder/parameters.csv`) for every gene.

## Networks
| set | topologies | what it is |
|---|---|---|
| `six_gene_random_networks` | 15 (5 groups x 3 networks) | 6 genes; groups `grn_n6_e5_pos100_density`, `grn_n6_e9_pos0_sign_ratio`, `grn_n6_e9_pos50_sign_ratio`, `grn_n6_e9_pos100_center`, `grn_n6_e13_pos100_density`. Name: genes (`n`), edges (`e`), percentage of activating edges (`pos`) and the property that is varied |
| `cycle_chain_autoreg_networks` | 48 (16 types x 3 networks) | one directed cycle plus feed-forward genes and optional self-regulation, 6 or 10 genes. Name: `grn_n<genes>_e<edges>_c<cycle length>_a<self-loops>_pos<% activating>_rep<k>`. Every network has exactly one strongly connected core, and it is the cycle |
| `cyclic_g3` ... `cyclic_g6` | 4 | a single directed cycle of 3, 4, 5 or 6 activating genes |

The connectivity matrices are in `final_figure_data/benchmarks/synthetic_network/input_folder/` (`six_gene_random_networks/`, `cycle_chain_autoreg_networks/`, `cycle_networks/`, signed, rows = regulators, columns = targets), together with `parameters.csv`. The two sets are one analysis: the scripts take `--set` and treat both the same way.

`simulation_code/generating_networks.ipynb` creates all of them: `six_gene_random_networks/` (one call, seed 0), `cycle_chain_autoreg_networks/` (sizes 6 and 10, seed 0, with a manifest of every topology) and `cycle_networks/cycle_g3.txt` ... `cycle_g6.txt`. The random seed of each network is derived from its settings by a hash written out in the notebook, so the same networks come out on every machine. Tested with Python 3.12, numpy 2.2 and networkx 3.6; a different numpy version can change the random draws.

## Code: the 6,000-clone simulations

Only the 12,000-clone set is used for the benchmark (see "The 12,000-clone set" below). Replicates 5-9 of that set are pairs of the 6,000-clone simulations made by the scripts in this section; replicates 0-4 are simulated directly with 12,000 clones.

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `generating_networks.ipynb` | the connectivity matrices of all three sets above |
| | `simulate_network_configurations_6k_clones.py` | six_gene_random_networks (15 topologies) and cycle_chain_autoreg_networks (48 topologies), 10 replicates each, 6,000 clones (twin pairs) |
| | `run_simulate_network_configurations_6k_clones.sh` | SLURM array for the script above |
| | `simulate_cyclic_networks.py` | one script for all cycle sizes: the number of genes is read from `--input_matrix` (`input_folder/cycle_networks/cycle_g3.txt` ... `cycle_g6.txt`), 10 replicates of 6,000 clones, 1000 h before division (6000 h for 6 genes) |
| | `run_simulate_cyclic_networks.sh` | SLURM array, one task per cycle size |
| `analysis_code/` | `build_beeline_inputs.py` | writes the BEELINE inputs (`ExpressionData.csv`, `PseudoTime.csv`, `GroundTruthNetwork.csv`) of every simulation for the two schemes `t20_all` and `t1_t20`, into `simulation_data/beeline_input/`; the methods are run by `paper_analysis/benchmarks/beeline/run_beeline.py` (settings `beeline_settings_synthetic_12k_clones.json`) |

## Run: the 6,000-clone simulations
Simulations are written to `$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/simulation_data/` (`network_configurations_6k_clones/<set>/`, `cyclic_g<n>/`). Every script accepts other paths as arguments (see its header).

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
source env.sh                                   # from the repository root
cd paper_analysis/benchmarks/synthetic_network/simulation_code

# 6,000 clones; the array size must match the second argument
sbatch --array=0-7  run_simulate_network_configurations_6k_clones.sh six_gene_random_networks 8
sbatch --array=0-11 run_simulate_network_configurations_6k_clones.sh cycle_chain_autoreg_networks 12

# pure cycles of 3 to 6 genes
sbatch --array=0-3 run_simulate_cyclic_networks.sh
```

All launchers are resumable: a (network, replicate) whose output file already exists is skipped, so a timed-out job can simply be resubmitted. Add `--dry_run` to a script to list its simulations without running them. Each launcher expects its log folder to exist (see the header).

Output per simulation: `df_<network>_rep<k>_<timestamp>_ncells_<clones>_<network>_rep<k>_<hash>.csv` with one row per cell and time step (`clone_id` and `replicate` identify the twins; columns `gene_N_mRNA`, `gene_N_protein`, ...).

## The 12,000-clone set

The benchmark figures use 12,000 clones (twin pairs) per simulation: replicates 0-4 are new 12,000-clone simulations and replicates 5-9 are two stacked 6,000-clone simulations of the same network (the clones are independent, so a stacked pair is one 12,000-clone system). Each script reads its paths from a settings json next to it.

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `simulate_network_configurations_12k_clones.py`, `run_simulate_network_configurations_12k_clones.sbatch`, `simulation_settings_12k_clones.json` | the six-gene random networks (15), the cycle / chain / autoregulation networks (48) and the cycles of 3-6 genes with 12,000 clones, 5 replicates (6,000 h burn-in); one simulation per array task (`--array=0-334`) |
| | `stack_6k_to_12k_clones.py`, `run_stack_6k_to_12k_clones.sbatch`, `stacking_settings_12k_clones.json` | stacks pairs of the 6,000-clone simulations into the replicates 5-9 (the cycles of 3-5 genes are not stacked) |
| `analysis_code/` | `run_analysis_12k_clones.py` (`run_analysis_12k_clones.sbatch`, `analysis_settings_12k_clones.json`) | driver with one step per call: `check`, `twinfer`, `beeline_inputs`, `spearman` (together `prepare`), then, after the BEELINE runs, `metrics`, `metrics_extra`, `nonedge`, `inferred_network` |
| | `run_twinfer.py`, `compute_metrics.py`, `compute_metrics_signed.py`, `compute_sign_accuracy.py` | the scripts the driver calls: TwINFER scores of every gene pair, AUPRC x base rate and top-k F1 (undirected, directed, signed), and how often the sign of rho_cross gives the right sign of a found edge |
| `plot_code/` | `plot_radar_synthetic_networks.py`, `plot_parallel_synthetic_networks.py`, `plot_sweep_by_factor.py` | radar plots, parallel-coordinates plots, and AUPRC x base rate across one property of the six-gene random networks |
| | `plot_inferred_network.py`, `plot_inferred_network_undirected.py` | the network inferred by TwINFER and by the best BEELINE method next to the ground truth |
| | `plot_ground_truth_synthetic.py`, `plot_ground_truth_50pt.py`, `plot_ground_truth_50pt_sheets.py`, `plot_ground_truth_sheets_labelled.py` | the ground-truth networks: one PDF per sheet, one square PDF per network, and multi-page sheets |

The BEELINE methods are run between `prepare` and `metrics` by `paper_analysis/benchmarks/beeline/run_beeline.py` with `beeline_settings_synthetic_12k_clones.json`; the launchers are `run_beeline_synthetic_12k_clones.sbatch` (all methods except GENIE3) and `run_beeline_synthetic_12k_clones_genie3.sbatch`.

```bash
source env.sh                                   # from the repository root
S=paper_analysis/benchmarks/synthetic_network
sbatch $S/simulation_code/run_simulate_network_configurations_12k_clones.sbatch
sbatch $S/simulation_code/run_stack_6k_to_12k_clones.sbatch           # needs the 6,000-clone simulations above
python $S/analysis_code/run_analysis_12k_clones.py prepare
sbatch paper_analysis/benchmarks/beeline/run_beeline_synthetic_12k_clones.sbatch
sbatch paper_analysis/benchmarks/beeline/run_beeline_synthetic_12k_clones_genie3.sbatch
python $S/analysis_code/run_analysis_12k_clones.py metrics
python $S/analysis_code/run_analysis_12k_clones.py metrics_extra
```

