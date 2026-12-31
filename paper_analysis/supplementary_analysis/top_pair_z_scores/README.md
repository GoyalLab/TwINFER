# supplementary_analysis / top_pair_z_scores

The top 100 TF-gene pairs of 15 real datasets, ranked by unshared co-expression (|z_rho_Delta|), shared co-expression (|z_rho_s|) and total co-expression (|rho|).

Every human transcription factor of Lambert et al. (2018) is paired with every gene; both must be detected in at least 5 % of the cells of clones with at least two cells. Mouse genes and genes with older symbols are matched to the human lists by name. Listed pairs have a significant z_rho (Benjamini-Hochberg q <= 0.05). Targets that are not TFs are left out if they are on the exclusion list of the melanoma figure.

| File | Does |
|---|---|
| `real_data_loaders.py` | loads the cells, clones and values of each dataset |
| `match_gene_names.py` | matches gene names to the TF and exclusion lists, with the HGNC and MGI tables |
| `score_all_tf_gene_pairs.py` | z-scores, q-values and inference scenario of every pair |
| `run_score_all_tf_gene_pairs.sbatch` | the same on SLURM; its header has the command for each group of datasets |
| `top100_figure_filters.py` | gene filters and top-100 table of one dataset |
| `ranking_tables_pdf.py` | the three rankings of each dataset, and the LaTeX file of all datasets |

```bash
source env.sh                                   # from the repository root
cd paper_analysis/supplementary_analysis/top_pair_z_scores/analysis_code
DATA=$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/top_pair_z_scores/analysis_data
INPUT=$TWINFER_PROJECT_ROOT/final_figure_data/real_data_analysis_and_melanoma/input_folder
NAMES=$INPUT/gene_name_tables                   # detected genes of each dataset, HGNC and MGI tables
python3 match_gene_names.py $NAMES/dataset_genes.json $NAMES/hgnc_complete_set.txt $NAMES/MRK_List1.rpt $NAMES/HOM_MouseHumanSequence.rpt $INPUT/gene_names_to_match.csv
sbatch --array=0-9 run_score_all_tf_gene_pairs.sbatch standard full
python3 top100_figure_filters.py hESC_15h       # for each dataset
python3 ranking_tables_pdf.py rank hESC_15h $DATA
python3 ranking_tables_pdf.py tex $DATA         # after all datasets
```
