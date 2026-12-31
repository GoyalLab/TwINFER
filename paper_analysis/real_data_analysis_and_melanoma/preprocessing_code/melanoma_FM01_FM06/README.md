# Melanoma cells treated with vemurafenib, and untreated (WM989, FateMap barcodes): raw counts -> filtered counts with clone labels

**Raw data** (`raw_data/FateMap_GEO_and_barcode_tables`): GEO GSE233766 count matrices and the lineage-barcode tables of the FateMap study (Goyal et al.).

| | Treated | Untreated |
|---|---|---|
| Name in GEO | FM01 | FM06 |
| GEO samples (replicates A, B) | GSM7434407, GSM7434408 | GSM7434419, GSM7434420 |
| Mitochondrial counts | ≤ 26 % | ≤ 21 % |
| Genes detected | 200–7,200 | 200–5,000 |
| singletCode minimum UMIs | chosen by singletCode | 3 |
| Cells kept | 10,475 | 12,865 |

**Steps** (`call_clones_and_filter_cells.py treated` or `untreated`; launcher `run_call_clones_and_filter_cells.sbatch`)
1. Load the counts of both replicates.
2. Call clones with singletCode on the whole barcode table. A cell with several barcodes is kept if the same combination is found in another sample.
3. Keep cells that pass the filters in the table and have a clone label.

**Output**: `<REBUILD>/melanoma_treated_FM01/qc_filtered/` and `melanoma_untreated_FM06/qc_filtered/`: counts, genes, cells and `obs_metadata.csv` (clone label: `fatemap_clone_singletcode`).
