# real_data_analysis_and_melanoma

Real lineage-tracing datasets: melanoma (FateMap), breast cancer (Watermelon), human pluripotent stem cells, mouse haematopoiesis (LARRY), mouse reprogramming (CellTag), human T-cell progenitors, mouse embryos (DNA Typewriter, PeTrace) and a spatial melanoma xenograft (SpaceBar).

The figure has two parts:

* **Transcriptomic distance** (all datasets): cells of the same clone are closer in expression than random pairs of cells.
* **Melanoma** (FateMap, vemurafenib-treated = `FM01`, untreated = `FM06`): every TF–target pair is split into a shared part (`z_rho_s`, between clones) and an unshared part (`z_rho_Delta`, within clones). The figure compares the top pairs of the three scores (Venn diagram), the transcription factors over-represented among them (TF enrichment) and the biological programmes of their targets (GSEA), and shows 16 example pairs.

## Code

| Folder | Script | Does |
|---|---|---|
| `preprocessing_code/` | one folder per dataset | how each raw dataset was turned into the count matrix and the clone (or sister-pair) labels: raw-data sources, scripts in run order, outputs |
| `analysis_code/transcriptomic_distance_analysis/` | `pca5k.py` | PCA on the top 5,000 highly variable genes of every dataset |
| | `pair_distance.py` | PCA distance of clonal pairs and of random pairs (clone-balanced), per dataset |
| | `run_pca5k_and_pair_distance.sbatch`, `run_pca5k_and_pair_distance_PeTrace_E9.5.sbatch` | SLURM launchers of the two steps (PeTrace needs a large-memory node) |
| | `build_distance_plot_data.py` | the distances of the figure's panels → `plot_data/transcriptomic_distance_{pairs.csv.gz,panels.csv}` |
| `analysis_code/melanoma_tf_enrichment_gsea/` | `score_tf_target_pairs.py` | z-scores of every candidate pair: Lambert TFs × genes, both detected in ≥ 5 % of the barcoded cells (`--plan`, `--part`, `--combine`) |
| | `run_score_tf_target_pairs.sbatch` | SLURM array of the scoring (32 parts FM01, 2 parts FM06) |
| | `build_pair_lists.py` | pairs scored in both datasets, Stage I (BH on `z_rho`), Lambert regulators, gene filter; top-1000 lists; Venn regions; detection-matched TF enrichment; per-target best \|z\| → `plot_data/melanoma_venn_regions.csv`, `melanoma_tf_butterfly.csv`, `melanoma_tf_coexpression.csv` |
| | `build_melanoma_gene_sets.py` | the 17-set melanoma-specific library (Verfaillie 2015 proliferative / invasive, SOX10 and MITF targets, neural crest) from `input_folder/gene_set_sources/` → `input_folder/melanoma_specific.v2024.1.Hs.symbols.gmt` |
| | `gsea_target_sets.py` | preranked GSEA of the target rankings (Hallmark, melanoma-specific sets) → `plot_data/melanoma_gsea_heatmap_{hallmark,melanoma_specific}.csv` |
| `analysis_code/melanoma_example_pairs/` | `score_example_pairs.py` | shared / unshared decomposition of 16 example pairs (FM01, and the same pairs in FM06) → `plot_data/melanoma_example_pairs{,_FM06}.csv` |
| `plot_code/` | `plot_transcriptomic_distance.py` | `transcriptomic_distance_clonal_vs_random.pdf` |
| | `plot_melanoma_venn.py` | `tf_enrichment_fm01_fm06/venn_top1000_fm01_fm06_160pt_zrho_v3_common_genefilter_pct.pdf` |
| | `plot_melanoma_tf_enrichment.py` | `tf_enrichment_fm01_fm06/tf_enrichment_butterfly_unshared_shared_genefilter_nocap.pdf` (log axis), `tf_enrichment_coexpression_genefilter_nocap.pdf` |
| | `plot_melanoma_gsea_heatmap.py` | `gsea_fm01_fm06/gsea_nes_heatmap_{hallmark,melanoma_specific}_5pct_common_coexpr_genefilter_horizontal.pdf` |
| | `plot_melanoma_example_pairs.py` | `example_pairs_fm01/melanoma_example_pairs_{ratio_bars,scatter,scatter_untreated}.pdf` |

Every script has a header with its inputs, outputs, settings and usage.

## Methods in short (melanoma)

* **Scores**: `clone_twin_stats_matrix` of the package on CP10k values, exact variance, cells of clones with ≥ 2 cells. The 16 example pairs use the earlier package settings (`variance="normal_approximation"`, all barcoded cells), as stated in `score_example_pairs.py`.
* **Lists**: per dataset, the 1,000 listed pairs with the largest \|`z_rho`\| (co-expression), \|`z_rho_s`\| (shared) and \|`z_rho_Delta`\| (unshared). Ties (\|z\| equal to 9 decimals, e.g. the two directions of a TF–TF pair) are broken by TF and gene name.
* **TF enrichment**: observed pairs of a TF in a list divided by the number expected when the list is drawn at random from listed pairs of the same detection (10 × 10 deciles of TF and target detection).
* **GSEA**: classic preranked GSEA (all hits weighted equally) of the targets ranked by their best \|z\|; standard gene-permutation null over all ranked targets (1,000 permutations); BH within each library and ranking.

## Run

Data are read from and written to `$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/` (`final_data/`, `input_folder/`, `analysis_data/`, `plot_data/`); plots go to `$TWINFER_PROJECT_ROOT/final_plots/real_data_analysis_and_melanoma/`. Every script accepts other paths as arguments (see its header).

```bash
source env.sh                                  # from the repository root, after editing section A of env.sh (see paper_analysis/README.md)
A=paper_analysis/real_data_analysis_and_melanoma/analysis_code
P=paper_analysis/real_data_analysis_and_melanoma/plot_code

# transcriptomic distance (SLURM, one task per dataset), then the plot data and the plot
sbatch $A/transcriptomic_distance_analysis/run_pca5k_and_pair_distance.sbatch
python $A/transcriptomic_distance_analysis/build_distance_plot_data.py
python $P/plot_transcriptomic_distance.py

# melanoma: pair scores (plan on a login node, the parts on SLURM, then combine)
python $A/melanoma_tf_enrichment_gsea/score_tf_target_pairs.py --dataset FM01 --plan          # and FM06
sbatch $A/melanoma_tf_enrichment_gsea/run_score_tf_target_pairs.sbatch                         # FM01 ~370 CPU-h, FM06 ~4 CPU-h
python $A/melanoma_tf_enrichment_gsea/score_tf_target_pairs.py --dataset FM01 --combine --n-parts 32
python $A/melanoma_tf_enrichment_gsea/score_tf_target_pairs.py --dataset FM06 --combine --n-parts 2

# melanoma: lists, TF enrichment, GSEA (a few minutes each), then the plots
python $A/melanoma_tf_enrichment_gsea/build_melanoma_gene_sets.py                            # gene-set library of the GSEA (seconds)
python $A/melanoma_tf_enrichment_gsea/build_pair_lists.py
python $A/melanoma_tf_enrichment_gsea/gsea_target_sets.py
python $P/plot_melanoma_venn.py
python $P/plot_melanoma_tf_enrichment.py
python $P/plot_melanoma_gsea_heatmap.py

# melanoma: example pairs
python $A/melanoma_example_pairs/score_example_pairs.py
python $P/plot_melanoma_example_pairs.py
```
