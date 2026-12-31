# Mouse embryo (E13.5, DNA Typewriter; Yu et al.): lineage tree + GEO matrices -> sister pairs and counts

**Raw data**: GEO GSE341627 (`raw_data/DTT_GEO_GSE341627`) and the authors' repository github.com/shendurelab/dtt-mouse (`raw_data/DTT_authors_repo_tree`:
dated tree, cell metadata). The list of cells, `wanted_cells.csv`, is in `input_folder/`.

There are no clone labels. Twins are **sister pairs** of the dated lineage tree: two cells that are the only two children of one node, with the node dated E12.5
or later and both cells in the backbone tree (cells with >= 7 recorder tapes). The pairs are inferred from the recorder edits, not observed divisions.
The two cells can have different cell types. The dates are estimates of the original authors, based on the number of edits.

**Script**: `sister_pairs_and_counts.py` (launcher `run_sister_pairs_and_counts.sbatch`)

**Output** (`<REBUILD>/mouse_embryo_DTT/`)
- `sister_pairs_strict.csv`: 32,146 sister pairs.
- `matrix_column_to_ensembl.csv` (input of the later steps, not written by this script): Ensembl id and gene symbol of every matrix column.
- `counts_sister_pairs_and_single_cells.npz` and `counts_sister_pairs_and_single_cells_cells.csv`: counts of the 64,292 cells in sister pairs and of 52,130 single cells.
