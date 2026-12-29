# real_network

Seven published gene regulatory networks (3 to 36 genes), simulated with Boolean-rule regulation: each gene's promoter is switched by a function of its regulators, as in BoolODE / BEELINE. For every network, 10 replicate simulations of 12,000 cells run for 200 h (EMT: 600 h); then all cells divide once into 12,000 pairs of identical twin cells that are followed for 48 h.

| network | genes | edges | rules from | starts with |
|---|---|---|---|---|
| mCAD | 5 | 13 | BoolODE / BEELINE (curated) | Fgf8 on |
| VSC | 8 | 15 | BoolODE / BEELINE (curated) | all genes off |
| HSC | 11 | 26 | BoolODE / BEELINE (curated) | Cebpa, Pu1, Gata2 on |
| GSD | 19 | 76 | BoolODE / BEELINE (curated) | UGR on |
| B_cell_activation | 10 | 20 | generated from the signed network (Singh, Medina and Pongubala, PNAS 2005, Fig. 3) | all genes off |
| EMT | 17 (+ 9 miRNAs) | 55 | generated from the signed edge list (Ramirez, Kessler, Lu and Levine, npj Syst Biol Appl 2025) | every node at its K |
| Pluripotent | 36 | 85 | generated from the signed network (Keshet and Benvenisty, Cell Reports 2026) | all genes off |

Edges are counted without self-edges (autoregulation); `GroundTruthNetwork.csv` lists them too.

## Where the rules come from
- **mCAD, VSC, HSC, GSD**: the curated Boolean models shipped with BoolODE (https://github.com/Murali-group/BoolODE, folder `data/`, commit ba8884a). Rule files and initial conditions are used unchanged.
- **B_cell_activation, Pluripotent**: no curated rules exist for these gene sets. The rules are generated from a signed matrix with one convention: `target = (activator_1 or activator_2 ...) and not (repressor_1 or repressor_2 ...)`. A signed network contains no information on AND/OR between regulators, so regulators are treated as independent.
- **EMT** is the 17 transcription-factor genes of the EMT model with miRNAs (100 edges, 26 nodes). Transcription-factor edges follow the same convention, for the miRNA nodes too. Edges whose source is a miRNA act on the mRNA of the target gene (see Model).
- A gene that is never a target keeps its own state in the rule file and is simulated as unregulated (promoter rate k_on): Ikaros and PU_1 in B_cell_activation; SMARCC1, SOX2, SALL2, TEAD2, ZBTB12, ZNF286A and ZNF286B in Pluripotent.

`make_rule_files.py` writes the rule files from these sources, so the inputs can be rebuilt from scratch.

## Model
Promoter, mRNA and protein of every gene follow the benchmark parameters (k_off 8.6 /h, mRNA half-life 4 h, protein half-life 45 h, mRNA production 2 /h while the promoter is on, protein production 560 /h per mRNA).

The promoter switches on with the effective rate

`k_on_eff = (k_on + k_add_max a)(1 - r) + k_floor r`, with k_on = 2.64 /h (resting rate: the rate of an unregulated gene), k_floor = 0.66 /h (fully repressed) and k_add_max = 5.28 /h (so a fully activated gene has k_on + k_add_max = 7.92 /h = 3 k_on). In the script these are `RESTING_RATE`, `REPRESSED_RATE` and `ACTIVATION_AMPLITUDE`.

- The activity of a regulator is its Hill value `H = (P/K)^4 / (1 + (P/K)^4)`, P being its protein.
- A rule is evaluated as continuous logic: `x and y = xy`, `x or y = 1 - (1 - x)(1 - y)`, `not x = 1 - x`.
- The activation a is the rule evaluated with every repressor of the gene at activity 0 (a = 0 if the gene has no activator); the repression r is 1 minus the rule evaluated with every activator at activity 1 (r = 0 if the gene has no repressor).
- A gene with repressors only therefore runs from k_floor (fully repressed) up to k_on; a gene with activators only from k_on up to k_on + k_add_max; an unregulated gene stays at k_on.
- K of a gene is its protein level when every regulator of the network is at activity 0.5 (no calibration run); all outgoing edges of a gene use its K.

EMT with miRNAs: the 9 miRNAs have a promoter and an RNA but no protein (RNA production 5 times an mRNA, half-life 12 h). A miRNA edge multiplies the mRNA degradation rate of the target by `1 + C * mean(H of its miRNAs)`, C = 2. The miRNA columns are saved as `mirna_<name>_{A,I,RNA}` and are not used for inference.

The simulation is an exact Gillespie SSA: every reaction (promoter on/off, mRNA and protein production and degradation) is simulated one by one and all rates are recomputed after every event. 12,000 cells run from the start state to the division used for inference (200 h; EMT 600 h), divide into identical sisters, and both sisters run 48 h with independent noise.

## Code

| Folder | Script | Does |
|---|---|---|
| `simulation_code/` | `make_rule_files.py` | builds the rule files (and copies the initial conditions) into `input_folder/rules/` |
| | `simulate_real_networks.py` | simulates one network and replicate (the model and the exact SSA): 12,000 cells to the division, then the twin pairs for 48 h |
| | `run_simulate_real_networks.sh` | SLURM array over networks x replicates (task index = 10 * network + replicate; network order mCAD, VSC, HSC, GSD, B_cell_activation, EMT, Pluripotent) |
| `analysis_code/` | `run_twinfer.py` | TwINFER scores of every gene pair: `same_time` (both sisters at 20 h) and `two_time_points` (1 h and 20 h, the 12,000 clones split as described in the script) |
| | `compute_metrics.py` | AUPRC x base rate and top-k F1 of TwINFER and the other methods (undirected at one time point, directed at two) |
| | `compute_metrics_signed.py` | the signed versions of the same scores |
| | `build_beeline_inputs.py` | writes the inputs of the other methods for one network (`ExpressionData.csv`, `PseudoTime.csv`, `GroundTruthNetwork.csv`), one and two time points, into `simulation_data/beeline_input/real_networks_rule_model_ssa_or_12k/` |
| | `run_real_network_finals.sh` | all tables and figures: `A` = metrics, radars, ground truth, inferred networks; `B` = TwINFER scenarios and the plot of co-expressed pairs without a true edge |
| `plot_code/` | `plot_radar_real_networks.py` | radar plots (undirected, directed, signed) |
| | `plot_ground_truth_real.py`, `plot_ground_truth_real_combined.py`, `plot_ground_truth_small.py` | the ground-truth networks: one PDF per network, all networks in one PDF with gene names, and one square PDF per network |
| | `plot_inferred_network.py`, `plot_inferred_network_undirected.py` | the network inferred by TwINFER and by the best other method next to the ground truth |

## Run
Data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/real_network/` (`input_folder/`, `simulation_data/`, `analysis_data/`, `plot_data/`). Every script accepts other paths as arguments (see its header).

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
source env.sh                                   # from the repository root

# 1. rule files (seconds); needs the BoolODE data folder, --boolode_data defaults to $TWINFER_PROJECT_ROOT/code/BoolODE/data
python paper_analysis/benchmarks/real_network/simulation_code/make_rule_files.py

# 2. simulations: 70 array tasks, resumable (a finished replicate is skipped)
mkdir -p $TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/logs
sbatch --array=0-69 paper_analysis/benchmarks/real_network/simulation_code/run_simulate_real_networks.sh

# 3. TwINFER scores, metrics and plots
python paper_analysis/benchmarks/real_network/analysis_code/run_twinfer.py
python paper_analysis/benchmarks/real_network/analysis_code/compute_metrics.py
python paper_analysis/benchmarks/real_network/analysis_code/compute_metrics_signed.py
python paper_analysis/benchmarks/real_network/plot_code/plot_radar_real_networks.py
```

The other methods are run by `paper_analysis/benchmarks/beeline/run_other_methods.py` (runs `real_same_time` and `real_two_time_points`) and co-expression (Spearman) by `paper_analysis/benchmarks/analysis_code/run_compute_spearman_baseline.sh`.

`compute_metrics.py` also reads their results, `analysis_data/beeline_output/{same_time,two_time_points}/<network>/simrep<k>/<METHOD>/rankedEdges.csv`, run on the same cells as TwINFER, one run per replicate. `same_time` uses both sisters of all 12,000 clones at 20 h; `two_time_points` uses the 3,000 | 3,000 | 6,000 split of `run_twinfer.py` (3,000 clones at 1 h only, 3,000 at 20 h only, 6,000 with sister 1 at 1 h and sister 2 at 20 h), the clones taken in the order of the seed-101010 permutation of the clone ids.

Output per network, in `simulation_data/real_networks_rule_model_ssa_or_12k/<network>/`:
- `<network>_rep<k>_div<T>_twins.csv`: the twin pairs of the division at T h (200 h; EMT 600 h), every hour 0-48 h after the division: promoter state, mRNA and protein of each gene (`clone_id` identifies a pair)
- `<network>_rep<k>_metadata.json`: settings, K per gene, start genes; written last, so it marks a finished run
- `gene_order.txt` (gene_N and gene name) and `GroundTruthNetwork.csv` (signed edges with gene_N names, derived from the rules)
