# Preprocessing: two-time-point hPSC endoderm dataset

Raw sequencing to the three things the analysis starts from: the count matrix, one clone label per cell, and the ChIP-Atlas TF -> gene edges.
The paths of the raw inputs are in `settings.json`.

| Step | Script | Output (`final_figure_data/hpsc_data_analysis/preprocessing/`) |
|---|---|---|
| Alignment and cell calling | `original_scripts/run_cellranger_2wayTwINFER.sh` (Cell Ranger, GRCh38-2024-A) | Cell Ranger output |
| Lineage-barcode reads | `original_scripts/stepOne.py`, `stepTwo.R`, `stepThree.py`, `staggers.txt` (starcode) | read table per sample |
| Count matrix | `build_h5ad.py` (`run_build_h5ad.sbatch`) | `endo2_counts_mito20_min200genes.h5ad` |
| Clone labels | `call_clones.py` (singletCode, across-sample criterion) | `clone_labels.csv` |
| ChIP-Atlas edges | `chip_atlas_edges.py` | `chip_atlas_tf_gene_edges.tsv` |

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
python build_h5ad.py
python call_clones.py
python chip_atlas_edges.py
```

## Other inputs

- ChIP-Atlas (https://chip-atlas.org): Target Genes tables (hg38, TSS +- 5 kb) and `experimentList.tab`. ChIP-Atlas is updated over time; the analysis uses a saved copy.
- Lambert et al. 2018 human TF catalogue.

## `original_scripts/`

Unchanged copies of the scripts this folder was ported from, with the collaborators' own paths. `build_endo_dataset.py` (count matrix and first clone columns),
`endo2_cross_sample_singletcode.py` (clone labels), `chip_candidates.py` (ChIP edges), their job scripts, and `HPSC_REPRODUCTION.md` (notes on the clone-calling recipe).
