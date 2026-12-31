# Breast cancer cells (T47D, Watermelon barcodes; naive, lag, late): raw counts -> filtered counts with clone labels

**Raw data** (`raw_data/Watermelon_cellranger_and_barcodes`): Cell Ranger output of six samples (three stages, two replicates) and the table
`Watermelon_barcode_cellID_UMIcounts.csv`
(singletCode study, Zhang, Melzer et al. 2024, Cell Genomics, doi 10.1016/j.xgen.2024.100592; data: figshare, doi 10.6084/m9.figshare.25478680).

**Steps** (`call_clones_and_filter_cells.py`; launcher `run_call_clones_and_filter_cells.sbatch`)
1. Load the counts of the six samples.
2. Call clones with singletCode on the barcode table of all six samples together. A cell with several barcodes is kept if the same combination is
   found in another sample.
3. Keep cells with a clone label that pass the filters: naive ≤ 20 % mitochondrial counts and 2,500–7,500 genes; lag and late ≤ 25 % and 2,500–8,000 genes.

**Output**: `<REBUILD>/breast_cancer_Watermelon/qc_filtered/` (all stages) and `breast_cancer_Watermelon_<stage>/qc_filtered/`: counts, genes, cells and `obs_metadata.csv`
(clone label: `fatemap_clone_singletcode`). The figure uses the naive stage.
