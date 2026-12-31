# T cells (human T-cell progenitors, Michaels et al. 2024; T1 = day 5, T2 = day 10): GEO matrices + lineage-barcode reads -> filtered counts and clones

**Raw data**: GEO GSE248549 (GSM7916614 T1, GSM7916615 T2; `raw_data/Michaels_GEO`) and the lineage-barcode amplicon FASTQs
(SRA SRR26941209-12, -15, -16, -19, -20; `raw_data/Michaels_TLB_fastq`).

**Script**: `call_clones_and_filter_cells.py` (launcher `run_call_clones_and_filter_cells.sbatch`)
1. Cells with <= 20 % mitochondrial counts and >= 200 genes are kept: 8,478 cells (T1) and 5,747 cells (T2).
2. Lineage barcodes are read from the FASTQs and filtered with the rules of the original paper.
   A cell is identified by its sample and its cell barcode, because 13 cell barcodes occur in both samples.
3. Cells that share a lineage barcode are linked. Groups held together by few links are cut, and cells with few links are removed.

**Output** (`<REBUILD>/t_cell_Michaels/`): `michaels_T1_qc.h5ad`, `michaels_T2_qc.h5ad` (counts) and `cell_to_clone.csv` (cell_barcode, sample, clone_id).

**Limitation**: step 3 depends on the order in which Python goes through sets of cells. The launcher fixes this order (`PYTHONHASHSEED=0`), so its runs are
reproducible. The clone table of the figure was made without a fixed order. It has 1,371 clones and 4,118 cells; runs with 20 different orders gave
1,359-1,372 clones, with other clone names.
