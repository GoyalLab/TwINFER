# Preprocessing: two-time-point hESC endoderm dataset

Raw sequencing to the three things the analysis starts from: the count matrix, one clone label per cell, and the ChIP-Atlas TF -> gene edges.
The paths of the raw inputs are in `settings.json`.

| Step | Script | Output (`final_figure_data/hesc_data_analysis/preprocessing/`) |
|---|---|---|
| Alignment and cell calling | `original_scripts/run_cellranger_2wayTwINFER.sh` (Cell Ranger, GRCh38-2024-A) | Cell Ranger output |
| Lineage-barcode reads | `original_scripts/stepOne.py`, `stepTwo.R`, `stepThree.py`, `staggers.txt` (starcode) | read table per sample |
| Count matrix | `build_h5ad.py` (`run_build_h5ad.sbatch`) | `endo2_counts_mito20_min200genes.h5ad` |
| Clone labels | `call_clones.py` (singletCode, across-sample criterion) | `clone_labels.csv` |
| Gene names | `match_gene_names.py` (HGNC previous symbols) | `gene_names_to_match.csv` |
| TBXT and ZUP1 targets | `chip_atlas_peak_targets.py` (ChIP-Atlas has peak files but no Target Genes table under these names) | one table per TF, folder `chipatlas_from_peaks_dir` of `settings.json` |
| ChIP-Atlas edges | `chip_atlas_edges.py` | `chip_atlas_tf_gene_edges.tsv` |

The barcode library was sequenced twice. The clone labels use both runs: the FASTQ files of the two runs are joined (`cat run1_R1.fastq.gz run2_R1.fastq.gz > R1.fastq.gz`, the same for R2) and given to `stepOne.py`.
`stepThree.py` then clusters the barcodes of both samples together with starcode (first 50 bases, Levenshtein distance 7: column `BC50StarcodeD7`).
The barcode column stored in the h5ad file comes from the first run alone (distance 8: `BC50StarcodeD8`). The two tables are the entries `barcode_reads_clones` and `barcode_reads_h5ad` of `settings.json`.

```bash
source /path/to/TwINFER/env.sh      # your edited copy of env.sh.example
$TWINFER_PYTHON build_h5ad.py
$TWINFER_PYTHON call_clones.py
$TWINFER_PYTHON match_gene_names.py
$TWINFER_PYTHON chip_atlas_peak_targets.py
$TWINFER_PYTHON chip_atlas_edges.py
```

## Other inputs

- ChIP-Atlas (https://chip-atlas.org): Target Genes tables (hg38, TSS +- 5 kb) and `experimentList.tab`. ChIP-Atlas is updated over time; the analysis uses a saved copy.
- ChIP-Atlas peak files (threshold 05) of the TBXT ("T") and ZUP1 ("ZUFSP") experiments; RefSeq gene positions (UCSC `refGene`, hg38); HGNC gene names.
- Lambert et al. 2018 human TF catalogue.
