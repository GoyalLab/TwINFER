# CellTag (mouse LSK cells, CellTag-multi; days 2.5 and 5): Cell Ranger matrices + CellTag reads -> filtered cells with clone labels

**Raw data** (`raw_data/CellTag3_GEO_copy`): GEO GSM6681127 (day 2.5) and GSM6681128-GSM6681135 (day 5) Cell Ranger `filtered_feature_bc_matrix.h5`,
`all_samples.csv` (CellTag reads, one row per UMI) and the clone table of the original authors, `hsc.rna&atac.r1&2_master_v2.csv`.

**Script**: `call_clones_and_filter_cells.py` (launcher `run_call_clones_and_filter_cells.sbatch`)
1. A CellTag counts for a cell if it has more than 1 UMI.
2. Cells are matched to the Cell Ranger matrices. Day 5 cells found in none or in several of the eight day 5 matrices are left out.
3. Cells with <= 20 % mitochondrial counts and >= 200 genes are kept.
4. Clones: cells with 2-25 CellTags are linked if the Jaccard similarity of their tags is >= 0.6, and connected cells form a clone. Large clones with few links
   are split. The functions of the original authors are used (`celltag_authors_clone_functions.py`,
   from [CellTag-multi-2023](https://github.com/morris-lab/CellTag-multi-2023)); please cite their paper if you use them.

**Data and clone-calling functions**: Jindal et al., "Single-cell lineage capture across genomic modalities with CellTag-multi reveals fate-specific gene
regulatory changes", Nature Biotechnology 2024, 42:946-959, [doi:10.1038/s41587-023-01931-4](https://doi.org/10.1038/s41587-023-01931-4).

**Python**: 3.10 with igraph < 0.10 (`environment_celltag_py310.yml`). Set `CELLTAG_PYTHON` to its python before running the launcher.

**Output** (`<REBUILD>/mouse_LSK_CellTag/`): `celltag_clones_repaired_nopad.h5ad`, 54,657 cells, log1p of counts per 10,000, clone label `repaired_clone`;
`celltag_clones_repaired_nopad_counts.h5ad`, the same cells with counts. `Time point` is 2 for day 2.5 and 4 for day 5.
