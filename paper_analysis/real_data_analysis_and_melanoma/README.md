# real_data_analysis_and_melanoma

Real lineage-tracing datasets: melanoma (FateMap), breast cancer (Watermelon), human pluripotent stem cells, mouse haematopoiesis (LARRY), mouse LSK cells (CellTag), human T-cell progenitors, mouse embryos (DNA Typewriter, PEtracer) and a spatial melanoma xenograft (SpaceBar).

The figure has two parts:

* **Transcriptomic distance** (all datasets): cells of the same clone are closer in expression than random pairs of cells. The two mouse embryo datasets have no clone labels; their clonal pairs are sister pairs of the lineage tree (two cells that are the only two children of one node, dated at most 1 day before collection), whatever the cell types of the two cells.
* **Melanoma** (FateMap, vemurafenib-treated and untreated; named FM01 and FM06 in GEO): every TF–target pair is split into a shared part (`z_rho_s`, between clones) and an unshared part (`z_rho_Delta`, within clones). The figure compares the top pairs of the three scores (Venn diagram) and the transcription factors over-represented among them (TF enrichment), and shows 16 example pairs.

## Code

| Folder | Script | Does |
|---|---|---|
| `preprocessing_code/` | one folder per dataset | how each raw dataset was turned into the count matrix and the clone (or sister-pair) labels: raw-data sources, scripts in run order, outputs |
| `analysis_code/transcriptomic_distance_analysis/` | `pca_on_top_5000_variable_genes.py` | PCA on the top 5,000 highly variable genes of every dataset |
| | `distance_of_clonal_and_random_pairs.py` | PCA distance of clonal pairs and of random pairs (clone-balanced), per dataset |
| | `run_pca_and_pair_distance.sbatch`, `run_pca_and_pair_distance_petracer_E9.5.sbatch` | SLURM launchers of the two steps (PEtracer needs a large-memory node) |
| | `build_distance_plot_data.py` | the distances of the figure's panels → `plot_data/transcriptomic_distance_{pairs.csv.gz,panels.csv}` |
| `analysis_code/melanoma_tf_gene_pairs/` | `score_tf_target_pairs.py` | z-scores of every candidate pair: Lambert TFs × genes, both detected in ≥ 5 % of the barcoded cells (`--plan`, `--part`, `--combine`) |
| | `run_score_tf_target_pairs.sbatch` | SLURM array of the scoring (32 parts treated, 2 parts untreated) |
| | `select_top_pairs_and_tf_enrichment.py` | pairs scored in both datasets, Stage I (BH on `z_rho`), Lambert regulators, gene filter; top-1000 lists; Venn regions; detection-matched TF enrichment → `plot_data/melanoma_venn_regions.csv`, `melanoma_tf_butterfly.csv`, `melanoma_tf_coexpression.csv` |
| `analysis_code/melanoma_example_pairs/` | `score_example_pairs.py` | shared / unshared decomposition of 16 example pairs, in treated and untreated cells → `plot_data/melanoma_example_pairs_{treated,untreated}.csv` |
| `plot_code/` | `plot_transcriptomic_distance.py` | `transcriptomic_distance_clonal_vs_random.pdf` |
| | `plot_melanoma_venn.py` | `melanoma_top_pairs/melanoma_venn_top1000.pdf` |
| | `plot_melanoma_tf_enrichment.py` | `melanoma_top_pairs/melanoma_tf_enrichment_shared_unshared.pdf` (log axis), `melanoma_tf_enrichment_coexpression.pdf` |
| | `plot_melanoma_example_pairs.py` | `melanoma_example_pairs/melanoma_example_pairs_{treated,untreated}.pdf` |

Every script has a header with its inputs, outputs, settings and usage.

## Methods in short (melanoma)

* **Scores**: `clone_twin_stats_matrix` of the package on CP10k values, exact variance, cells of clones with ≥ 2 cells. The 16 example pairs use the same settings; they were chosen as examples in treated cells, not taken from the top-1,000 lists.
* **Genes**: a gene must be detected in ≥ 5 % of all barcoded cells (treated: 10,475 cells); the scores use only cells of clones with ≥ 2 cells (treated: 6,604).
* **Regulators**: the human transcription factors of Lambert et al. 2018 (`input_folder/TF_names_v_1.01.txt`), without CENPA, which is a histone. Nine of them are in the data under an older gene name (`input_folder/TF_old_gene_names.csv`).
* **Targets**: cell-cycle, translation, protein-folding and histone genes, mitochondrial genes, MALAT1, NEAT1, XIST and FIRRE are left out (`input_folder/exclusion_list_B.json`; genes under an older name: `input_folder/exclusion_list_old_gene_names.csv`). Transcription factors are never left out as targets.
* **TF–TF pairs**: a pair of two transcription factors is counted once, not once per direction.
* **Lists**: per dataset, the 1,000 listed pairs with the largest \|`z_rho`\| (co-expression), \|`z_rho_s`\| (shared) and \|`z_rho_Delta`\| (unshared). Ties (\|z\| equal to 9 decimals, e.g. the two directions of a TF–TF pair) are broken by TF and gene name.
* **TF enrichment**: observed pairs of a TF in a list divided by the number expected when the list is drawn at random from listed pairs of the same detection (10 × 10 deciles of TF and target detection).

## Run

Data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/` (`final_data/`, `input_folder/`, `analysis_data/`, `plot_data/`); plots go to `$TWINFER_PROJECT_ROOT/final_plots/real_data_analysis_and_melanoma/`. Every script accepts other paths as arguments (see its header).

```bash
source env.sh                                  # from the repository root, after editing section A of env.sh (see paper_analysis/README.md)
A=paper_analysis/real_data_analysis_and_melanoma/analysis_code
P=paper_analysis/real_data_analysis_and_melanoma/plot_code

# transcriptomic distance (SLURM, one task per dataset), then the plot data and the plot
sbatch $A/transcriptomic_distance_analysis/run_pca_and_pair_distance.sbatch
sbatch $A/transcriptomic_distance_analysis/run_pca_and_pair_distance_petracer_E9.5.sbatch       # PEtracer, large-memory node; wait for both jobs
$TWINFER_PYTHON $A/transcriptomic_distance_analysis/build_distance_plot_data.py
$TWINFER_PYTHON $P/plot_transcriptomic_distance.py

# melanoma: pair scores (plan on a login node, the parts on SLURM, then combine)
$TWINFER_PYTHON $A/melanoma_tf_gene_pairs/score_tf_target_pairs.py --dataset treated --plan       # and untreated
sbatch $A/melanoma_tf_gene_pairs/run_score_tf_target_pairs.sbatch                         # treated ~370 CPU-h, untreated ~4 CPU-h
$TWINFER_PYTHON $A/melanoma_tf_gene_pairs/score_tf_target_pairs.py --dataset treated --combine --n-parts 32
$TWINFER_PYTHON $A/melanoma_tf_gene_pairs/score_tf_target_pairs.py --dataset untreated --combine --n-parts 2

# melanoma: lists and TF enrichment (a few minutes), then the plots
$TWINFER_PYTHON $A/melanoma_tf_gene_pairs/select_top_pairs_and_tf_enrichment.py
$TWINFER_PYTHON $P/plot_melanoma_venn.py
$TWINFER_PYTHON $P/plot_melanoma_tf_enrichment.py

# melanoma: example pairs
$TWINFER_PYTHON $A/melanoma_example_pairs/score_example_pairs.py
$TWINFER_PYTHON $P/plot_melanoma_example_pairs.py
```
